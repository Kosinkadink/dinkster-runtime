"""Lane-only control for one H3 diagnostic run. Not product code.

Installed by the lane's managed MiniMax pack wrapper after the fidelity tap. It replaces
one value: the text encoder's encode_buffer return, which becomes a recorded tensor read
from TEMP/lane-h3-inject/conditioning.f32, where TEMP is the worker's temporary directory.
Everything else in the run is as the pack has it.

The control does nothing unless TEMP/lane-h3-inject exists when the module is installed.
Then TEMP/lane-h3-inject/expected.json names the two digests and the shape as
{"encoder_sha256": ..., "injected_sha256": ..., "shape": [rows, 5120]}.

The control fails closed. The run is stopped with an error unless

- the encoder's own output has the digest EXPECTED_ENCODER (the output of the run the
  recorded tensor is compared with), and
- the bytes read for injection have the digest EXPECTED_INJECTED, and
- the text rows that reach sample_av have the digest EXPECTED_INJECTED, with no negative
  prompt, tags, images, audio, guides or controls beside them, and
- the encoder was replaced exactly once before sampling starts.

Each check writes a note under TEMP/lane-h3-tap before it can stop the run.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import os
import tempfile
import threading
import time

EXPECTED_ENCODER = ""
EXPECTED_INJECTED = ""
SHAPE: tuple[int, ...] = ()
MARK = "__lane_conditioning_control__"

_LOCK = threading.Lock()
_STATE = {"injections": 0, "samples": 0}


class ControlRefused(RuntimeError):
    """A guard of the conditioning control did not hold."""


def _note(name: str, facts: dict) -> None:
    directory = os.path.join(tempfile.gettempdir(), "lane-h3-tap")
    os.makedirs(directory, exist_ok=True)
    stem = os.path.join(directory, name)
    facts = {"name": name, "epoch_ns": time.time_ns(), "pid": os.getpid(), **facts}
    with open(stem + ".json.part", "w") as stream:
        json.dump(facts, stream, indent=1)
    os.replace(stem + ".json.part", stem + ".json")


def _digest(view: memoryview) -> str:
    return hashlib.sha256(view.tobytes()).hexdigest()


def _refuse(name: str, facts: dict, reason: str) -> None:
    _note(name, {**facts, "passed": False, "refused": reason})
    raise ControlRefused(f"H3 conditioning control: {reason}")


def _replace_encoder_output(function):
    @functools.wraps(function)
    def controlled(*args, **kwargs):
        own = function(*args, **kwargs)
        with _LOCK:
            index = _STATE["injections"]
            _STATE["injections"] = index + 1
        facts = {
            "call": index,
            "encoder_shape": list(own.shape),
            "encoder_format": own.format,
            "expected_encoder_sha256": EXPECTED_ENCODER,
            "expected_injected_sha256": EXPECTED_INJECTED,
        }
        name = f"control_encoder-{index}"
        if index != 0:
            _refuse(name, facts, "the encoder ran more than once")
        if tuple(own.shape) != SHAPE or own.format != "f":
            _refuse(name, facts, "the encoder output is not float32 of the expected shape")
        facts["encoder_sha256"] = _digest(own)
        if facts["encoder_sha256"] != EXPECTED_ENCODER:
            _refuse(name, facts, "the encoder output differs from the recorded run")
        path = os.path.join(tempfile.gettempdir(), "lane-h3-inject", "conditioning.f32")
        with open(path, "rb") as stream:
            data = stream.read()
        facts["injected_bytes"] = len(data)
        facts["injected_sha256"] = hashlib.sha256(data).hexdigest()
        if len(data) != SHAPE[0] * SHAPE[1] * 4 or facts["injected_sha256"] != EXPECTED_INJECTED:
            _refuse(name, facts, "the tensor read for injection is not the expected one")
        owned = (ctypes.c_float * (SHAPE[0] * SHAPE[1])).from_buffer_copy(data)
        replaced = memoryview(owned).cast("B").cast("f", SHAPE)
        facts["returned_sha256"] = _digest(replaced)
        if facts["returned_sha256"] != EXPECTED_INJECTED:
            _refuse(name, facts, "the returned view does not hold the expected bytes")
        _note(name, {**facts, "passed": True})
        return replaced

    setattr(controlled, MARK, True)
    return controlled


def _check_sampler_input(function):
    @functools.wraps(function)
    def controlled(*args, **kwargs):
        with _LOCK:
            index = _STATE["samples"]
            _STATE["samples"] = index + 1
            injections = _STATE["injections"]
        # args[0] is the sampler; the pack passes the text rows and the negative next.
        positive = args[1] if len(args) > 1 else kwargs.get("positive")
        negative = args[2] if len(args) > 2 else kwargs.get("negative")
        facts = {
            "call": index,
            "injections_before": injections,
            "expected_injected_sha256": EXPECTED_INJECTED,
            "negative_is_none": negative is None,
            "positional_arguments": len(args) - 1,
        }
        empty = {}
        for key in ("positive_tags", "negative_tags", "positive_images", "negative_images",
                    "positive_audio", "negative_audio", "keyframes", "controls"):
            empty[key] = len(kwargs.get(key) or ())
        facts["lengths"] = empty
        facts["positive_prune_ratio"] = kwargs.get("positive_prune_ratio", 0.0)
        facts["prefix_is_none"] = kwargs.get("prefix") is None
        name = f"control_sample_av-{index}"
        if index != 0:
            _refuse(name, facts, "sampling ran more than once")
        if injections != 1:
            _refuse(name, facts, "the encoder output was not replaced exactly once before sampling")
        if not isinstance(positive, memoryview):
            _refuse(name, facts, "the text rows are not a memoryview")
        facts["positive_shape"] = list(positive.shape)
        facts["positive_format"] = positive.format
        # The pack passes the rows with or without a leading batch of one.
        if tuple(positive.shape) not in (SHAPE, (1, *SHAPE)) or positive.format != "f":
            _refuse(name, facts, "the text rows are not float32 of the expected shape")
        facts["positive_sha256"] = _digest(positive)
        if facts["positive_sha256"] != EXPECTED_INJECTED:
            _refuse(name, facts, "the text rows at sample_av are not the injected tensor")
        if (negative is not None or any(empty.values()) or facts["positive_prune_ratio"] != 0.0
                or not facts["prefix_is_none"]):
            _refuse(name, facts, "sample_av received conditioning beside the text rows")
        _note(name, {**facts, "passed": True})
        return function(*args, **kwargs)

    setattr(controlled, MARK, True)
    return controlled


_CONTROLS = {
    "encoder": ("encode_buffer", _replace_encoder_output),
    "diffusion": ("sample_av", _check_sampler_input),
}


def _wrap_engine(kind: type, purpose: object) -> None:
    entry = _CONTROLS.get(purpose) if isinstance(purpose, str) else None
    if entry is None:
        return
    method, control = entry
    with _LOCK:
        current = getattr(kind, method)
        if not getattr(current, MARK, False):
            setattr(kind, method, control(current))


def install() -> None:
    global EXPECTED_ENCODER, EXPECTED_INJECTED, SHAPE
    from . import native

    folder = os.path.join(tempfile.gettempdir(), "lane-h3-inject")
    if getattr(native, MARK, False) or not os.path.isdir(folder):
        return
    with open(os.path.join(folder, "expected.json")) as stream:
        expected = json.load(stream)
    EXPECTED_ENCODER = expected["encoder_sha256"]
    EXPECTED_INJECTED = expected["injected_sha256"]
    SHAPE = tuple(expected["shape"])
    inner = native._engine

    @functools.wraps(inner)
    def engine(*args, **kwargs):
        value = inner(*args, **kwargs)
        # No exception is caught here: an engine that cannot be put under control is not used.
        # Since the packs run under grants, `_engine` returns the engine and its grant.
        model = value[0] if isinstance(value, tuple) else value
        _wrap_engine(type(model), args[1] if len(args) > 1 else kwargs.get("purpose"))
        return value

    native._engine = engine
    setattr(native, MARK, True)
