"""Qwen-Image text encoding and sampling over host float32 buffers.

Each stage loads and runs under a managed grant and takes its device and host memory
from the runtime's shared pool. A caller passes no memory figure and needs no Torch. The
runtime has no load of either stage for a caller without a grant.
"""

from __future__ import annotations

import ctypes
import json
import weakref
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Any

from .patcher import (
    _CANCEL_PROBE,
    _DISPATCH,
    _STEP_PROGRESS,
    DinksterBackend,
    ManagedGrant,
    RankPlan,
    _bind,
    _DiffusionRanks,
    _f32_input,
    _get_ffi,
    _raise_last_err,
    _SampleEvents,
)

_FAILED = ctypes.c_size_t(-1).value
_FLOATS = ctypes.POINTER(ctypes.c_float)


class _Prompt(ctypes.Structure):
    _fields_ = [("text", _FLOATS), ("text_len", ctypes.c_size_t)]


@cache
def _ffi() -> ctypes.CDLL:
    lib = _get_ffi()
    size, handle, path = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p
    grant = ctypes.c_uint64
    signatures = {
        "dk_qwen_image_route_supports": ([path], ctypes.c_int32),
        "dk_managed_qwen_image_sampler_create": (
            [grant, ctypes.POINTER(handle), size, path], handle
        ),
        "dk_qwen_image_sample_f32": (
            [handle, ctypes.POINTER(size), size, ctypes.c_uint64, size, ctypes.c_float, path, path,
             ctypes.c_double, ctypes.POINTER(_Prompt), ctypes.POINTER(_Prompt), size, size,
             _FLOATS, size, _CANCEL_PROBE, _STEP_PROGRESS, _DISPATCH],
            ctypes.c_int32,
        ),
        "dk_managed_qwen_image_text_encoder_create_on_backends": (
            [grant, ctypes.POINTER(handle), size, path, path], handle
        ),
        "dk_qwen_image_text_encoder_dispatch": ([handle], path),
        "dk_qwen_image_text_encoder_mapped_bytes_by_device": (
            [handle, ctypes.POINTER(size), size], size
        ),
        "dk_managed_qwen_image_text_encoder_bind": ([grant, handle], ctypes.c_int32),
        "dk_qwen_image_text_encoder_destroy": ([handle], None),
        "dk_qwen_image_text_width": ([], size),
        "dk_qwen_image_text_rows": ([handle, path], size),
        "dk_qwen_image_text_encode": ([handle, path, _FLOATS, size], ctypes.c_int32),
        "dk_qwen_image_text_encoder_park": ([handle], size),
        "dk_qwen_image_text_encoder_mapped_bytes": ([handle], size),
        "dk_qwen_image_text_encoder_weight_owners": ([handle], handle),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    return lib


def qwen_image_route_supports(checkpoint: str | Path) -> bool:
    """Whether `DinksterQwenImageSampler` samples this diffusion checkpoint."""
    lib = _ffi()
    supported = lib.dk_qwen_image_route_supports(str(checkpoint).encode())
    if supported < 0:
        _raise_last_err(lib, "dk_qwen_image_route_supports")
    return bool(supported)


def _require_grant(stage: str, grant: ManagedGrant | None) -> None:
    """Refuse a caller without a grant by the stage's name, before the library or the
    caller's backends are read."""
    if grant is None:
        raise RuntimeError(
            f"{stage} loads only under a managed grant. Pass the grant of the call "
            "that declared its checkpoint."
        )


def _load_under_grant(stage: str, export: str, grant: ManagedGrant | None, *args: Any) -> int:
    """Load `stage` through `export`, which the runtime has only under a grant."""
    _require_grant(stage, grant)
    lib = _ffi()
    handle = getattr(lib, export)(grant.number, *args)
    if not handle:
        _raise_last_err(lib, export)
    return handle


class DinksterQwenImageTextEncoder:
    """The Qwen2.5-VL language model of a Qwen-Image prompt, tokenizer included.

    `backend` is the device of the whole model, or a sequence of the devices of a split
    one, with `method` as `text_encoder_ranks` chose it: `pp` for a pipeline with a stage
    on each device, in their order, or `tp` for a tensor parallel rank on each, which the
    grant has to have declared with `tp_ranks` of that many. A load the runtime cannot
    make as asked raises, and nothing stands in for it."""

    def __init__(
        self, backend: DinksterBackend | Sequence[DinksterBackend], checkpoint_path: str | Path,
        *, grant: ManagedGrant, method: str = "single",
    ) -> None:
        _require_grant("DinksterQwenImageTextEncoder", grant)
        backends = (backend,) if isinstance(backend, DinksterBackend) else tuple(backend)
        handles = (ctypes.c_void_p * len(backends))(*(be._handle for be in backends))
        self._handle = _load_under_grant(
            "DinksterQwenImageTextEncoder",
            "dk_managed_qwen_image_text_encoder_create_on_backends", grant,
            handles, len(handles), method.encode(), str(checkpoint_path).encode(),
        )
        self._lib = _ffi()
        self._lock = Lock()
        self.backends = backends
        self.backend = backends[0]
        # What the model runs as, as `DinksterQwen3VlEncoder.dispatch` gives it.
        self.dispatch: dict[str, Any] = json.loads(
            self._lib.dk_qwen_image_text_encoder_dispatch(self._handle)
        )
        self._weight_owners = self._lib.dk_qwen_image_text_encoder_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_qwen_image_text_encoder_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    @property
    def mapped_vmm_bytes(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            return self._lib.dk_qwen_image_text_encoder_mapped_bytes(self._handle)

    def mapped_bytes_by_rank(self) -> list[int]:
        """Device bytes each part of the model holds now, in the order of `backends`."""
        sizes = (ctypes.c_size_t * len(self.backends))()
        with self._lock:
            if self._handle:
                self._lib.dk_qwen_image_text_encoder_mapped_bytes_by_device(
                    self._handle, sizes, len(sizes)
                )
        return list(sizes)

    def rows(self, prompt: str) -> int:
        """Rows of text states `prompt` encodes to. This runs the tokenizer alone."""
        with self._lock:
            rows = self._lib.dk_qwen_image_text_rows(self._handle, prompt.encode())
            if not rows:
                _raise_last_err(self._lib, "dk_qwen_image_text_rows")
            return rows

    def encode(self, prompt: str, *, grant: ManagedGrant) -> memoryview:
        """Return the owned `[rows, width]` text states of `prompt`, for a call that
        passes its own grant."""
        text = prompt.encode()
        with self._lock:
            width = self._lib.dk_qwen_image_text_width()
            rows = self._lib.dk_qwen_image_text_rows(self._handle, text)
            if not rows:
                _raise_last_err(self._lib, "dk_qwen_image_text_rows")
            states = (ctypes.c_float * (rows * width))()
            _bind(self._lib, "qwen_image_text_encoder", grant, self._handle)
            if self._lib.dk_qwen_image_text_encode(self._handle, text, states, len(states)):
                _raise_last_err(self._lib, "dk_qwen_image_text_encode")
        return memoryview(states).cast("B").cast("f", (rows, width))

    def park_to_host(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_qwen_image_text_encoder_park(self._handle)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_qwen_image_text_encoder_park")
            return freed


class DinksterQwenImageSampler(_DiffusionRanks):
    """Sample Qwen-Image latents on the host's assigned backends."""

    LATENT_CHANNELS = 16
    TEXT_WIDTH = 3584

    def __init__(
        self, checkpoint_path: str | Path, *, backends: tuple[DinksterBackend, ...],
        grant: ManagedGrant,
    ) -> None:
        handles = (ctypes.c_void_p * len(backends))(*(be._handle for be in backends))
        self._handle = _load_under_grant(
            "DinksterQwenImageSampler", "dk_managed_qwen_image_sampler_create", grant,
            handles, len(handles), str(checkpoint_path).encode(),
        )
        self._lib = _ffi()
        self._lock = Lock()
        self.backends = backends
        self._weight_owners = self._lib.dk_diffusion_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_mgpu_diffusion_engine_destroy(self._handle)
                self._handle = None
                self.backends = ()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    def sample(
        self,
        positive: memoryview,
        negative: memoryview | None,
        *,
        height: int,
        width: int,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
        grant: ManagedGrant,
        shift: float | None = None,
        granted_devices: int | None = None,
        backends: Sequence[DinksterBackend] | None = None,
        strategy: str = "auto",
        attention_schedule: str | None = None,
        attention_report: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
        dispatch: Callable[[RankPlan], None] | None = None,
    ) -> memoryview:
        """Denoise one `[1, 16, height, width]` latent from seeded noise on the simple
        schedule and return it in the VAE's own space, for a call that passes its own
        grant.

        A prompt is its `[rows, 3584]` text states. `negative` is read only when `cfg`
        is not 1. `shift` is the shift the ModelSamplingAuraFlow node sets; without one
        the model samples with its own. The sample may run on the ranks loaded on
        `backends`, the first of them as its rank zero, or else on the first
        `granted_devices` ranks. The runtime chooses the split from `strategy`, takes
        the first of those ranks the split uses, and reports its choice to `dispatch`,
        again when a later prediction of a preferred weights split moves its cut or
        leaves it no cut and the sample goes on with one device. Under a grant those
        are the ranks the grant's limits choose; `dispatch` is told their places among the
        devices the sample was handed.
        """
        if min(height, width) < 1 or not 0 <= seed < 2**64:
            raise ValueError("Expected positive latent dimensions and a uint64 seed")
        if shift is not None and not shift > 0:
            raise ValueError("Expected a positive sampling shift")

        def prompt(text: memoryview) -> _Prompt:
            if text.ndim != 2 or not text.shape[0] or text.shape[1] != self.TEXT_WIDTH:
                raise ValueError(f"Expected nonempty [rows, {self.TEXT_WIDTH}] Qwen-Image text")
            rows = _f32_input(text)
            return _Prompt(rows, len(rows))

        pos = prompt(positive)
        neg = prompt(negative) if negative is not None and cfg != 1 else None
        latent = (ctypes.c_float * (self.LATENT_CHANNELS * height * width))()
        events = _SampleEvents(cancelled, progress, dispatch)
        with self._lock, self._attention(attention_schedule, attention_report):
            ranks = self._granted_ranks(granted_devices, backends)
            _bind(self._lib, "diffusion", grant, self._handle)
            rc = self._lib.dk_qwen_image_sample_f32(
                self._handle, ranks, len(ranks),
                seed, steps, cfg, sampler.encode(), strategy.encode(), shift or 0.0,
                ctypes.byref(pos), ctypes.byref(neg) if neg is not None else None,
                height, width, latent, len(latent),
                events.cancelled, events.progress, events.dispatch,
            )
            if events.error is not None:
                raise events.error
            if rc != 0:
                _raise_last_err(self._lib, "dk_qwen_image_sample_f32")
        return memoryview(latent).cast("B").cast("f", (1, self.LATENT_CHANNELS, height, width))
