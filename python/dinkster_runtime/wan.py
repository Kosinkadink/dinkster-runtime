"""Wan text encoding and sampling over host float32 buffers, for the Wan models that
sample a video from text alone: Wan 2.1 T2V and Wan 2.2 TI2V 5B.

Each stage takes its device and host memory from the runtime's shared pool. A caller
passes no memory figure and needs no Torch. Decoding what is sampled is a separate stage.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from threading import Lock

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
    _load,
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
    signatures = {
        "dk_wan_route_supports": ([path], ctypes.c_int32),
        "dk_wan_sampler_create": ([ctypes.POINTER(handle), size, path], handle),
        "dk_wan_sample_f32": (
            [handle, ctypes.POINTER(size), size, ctypes.c_uint64, size, ctypes.c_float,
             ctypes.c_double, path, path, ctypes.POINTER(_Prompt), ctypes.POINTER(_Prompt),
             size, size, size, _FLOATS, size, _CANCEL_PROBE, _STEP_PROGRESS, _DISPATCH],
            ctypes.c_int32,
        ),
        "dk_wan_text_encoder_create": ([handle, path], handle),
        "dk_wan_text_encoder_destroy": ([handle], None),
        "dk_wan_text_width": ([handle], size),
        "dk_wan_text_rows": ([handle, path], size),
        "dk_wan_text_encode": ([handle, path, _FLOATS, size], ctypes.c_int32),
        "dk_wan_text_encoder_park": ([handle], size),
        "dk_wan_text_encoder_mapped_bytes": ([handle], size),
        "dk_wan_text_encoder_weight_owners": ([handle], handle),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    return lib


def wan_route_supports(checkpoint: str | Path) -> bool:
    """Whether `DinksterWanSampler` samples this diffusion checkpoint."""
    lib = _ffi()
    supported = lib.dk_wan_route_supports(str(checkpoint).encode())
    if supported < 0:
        _raise_last_err(lib, "dk_wan_route_supports")
    return bool(supported)


class DinksterWanTextEncoder:
    """The UMT5-XXL encoder of a Wan prompt, with the tokenizer its checkpoint carries.
    A grant that loads or runs it declares the checkpoint as `t5.text`."""

    def __init__(
        self, backend: DinksterBackend, checkpoint_path: str | Path, *,
        grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _ffi()
        self._lock = Lock()
        self.backend = backend
        self._handle = _load(
            self._lib, "wan_text_encoder", grant, backend._handle, str(checkpoint_path).encode()
        )
        self._weight_owners = self._lib.dk_wan_text_encoder_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_wan_text_encoder_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    @property
    def mapped_vmm_bytes(self) -> int:
        with self._lock:
            return self._lib.dk_wan_text_encoder_mapped_bytes(self._handle) if self._handle else 0

    def encode(self, prompt: str, *, grant: ManagedGrant | None = None) -> memoryview:
        """Return owned `[rows, width]` UMT5 states, at least 512 rows, zero past the
        prompt's last token. An encoder loaded with `grant=` encodes for a call that
        passes its own."""
        text = prompt.encode()
        with self._lock:
            width = self._lib.dk_wan_text_width(self._handle)
            rows = self._lib.dk_wan_text_rows(self._handle, text)
            if not rows:
                _raise_last_err(self._lib, "dk_wan_text_rows")
            states = (ctypes.c_float * (rows * width))()
            _bind(self._lib, "wan_text_encoder", grant, self._handle)
            if self._lib.dk_wan_text_encode(self._handle, text, states, len(states)):
                _raise_last_err(self._lib, "dk_wan_text_encode")
        return memoryview(states).cast("B").cast("f", (rows, width))

    def park_to_host(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_wan_text_encoder_park(self._handle)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_wan_text_encoder_park")
            return freed


class DinksterWanSampler(_DiffusionRanks):
    """Sample Wan video latents from text on the host's assigned backends. A grant that
    loads or runs it declares the checkpoint as `wan.diffusion`."""

    TEXT_WIDTH = 4096

    def __init__(
        self, checkpoint_path: str | Path, *, backends: tuple[DinksterBackend, ...],
        grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _ffi()
        self._lock = Lock()
        self.backends = backends
        handles = (ctypes.c_void_p * len(backends))(*(be._handle for be in backends))
        self._handle = _load(
            self._lib, "wan_sampler", grant, handles, len(handles), str(checkpoint_path).encode()
        )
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
        channels: int,
        frames: int,
        height: int,
        width: int,
        seed: int,
        steps: int,
        cfg: float,
        shift: float,
        sampler: str,
        granted_devices: int | None = None,
        backends: Sequence[DinksterBackend] | None = None,
        strategy: str = "auto",
        attention_schedule: str | None = None,
        attention_report: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
        dispatch: Callable[[RankPlan], None] | None = None,
        grant: ManagedGrant | None = None,
    ) -> memoryview:
        """Denoise one `[1, channels, frames, height, width]` latent from seeded noise on
        the simple schedule at the sampling shift `shift`, and return it in the VAE's own
        space. `channels` is the model's latent channels. A sampler loaded with `grant=`
        samples for a call that passes its own.

        A prompt is its `[rows, 4096]` UMT5 states. `negative` is read only when `cfg` is
        not 1. The sample may run on the ranks loaded on `backends`, the first of them as
        its rank zero, or else on the first `granted_devices` ranks. The runtime chooses
        the split from `strategy`, takes the first of those ranks the split uses, and
        reports its choice to `dispatch`, again when a later prediction of a preferred
        weights split moves its cut or leaves it no cut and the sample goes on with one
        device. Under a grant those
        are the ranks the grant's limits choose; `dispatch` is told their places among the
        devices the sample was handed.
        """
        if min(channels, frames, height, width) < 1 or not 0 <= seed < 2**64:
            raise ValueError("Expected positive latent dimensions and a uint64 seed")

        def prompt(text: memoryview) -> _Prompt:
            if text.ndim != 2 or not text.shape[0] or text.shape[1] != self.TEXT_WIDTH:
                raise ValueError(f"Expected nonempty [rows, {self.TEXT_WIDTH}] Wan text")
            rows = _f32_input(text)
            return _Prompt(rows, len(rows))

        pos = prompt(positive)
        neg = prompt(negative) if negative is not None and cfg != 1 else None
        latent = (ctypes.c_float * (channels * frames * height * width))()
        events = _SampleEvents(cancelled, progress, dispatch)
        with self._lock, self._attention(attention_schedule, attention_report):
            ranks = self._granted_ranks(granted_devices, backends)
            _bind(self._lib, "diffusion", grant, self._handle)
            rc = self._lib.dk_wan_sample_f32(
                self._handle, ranks, len(ranks),
                seed, steps, cfg, shift, sampler.encode(), strategy.encode(),
                ctypes.byref(pos), ctypes.byref(neg) if neg is not None else None,
                frames, height, width, latent, len(latent),
                events.cancelled, events.progress, events.dispatch,
            )
            if events.error is not None:
                raise events.error
            if rc != 0:
                _raise_last_err(self._lib, "dk_wan_sample_f32")
        return memoryview(latent).cast("B").cast("f", (1, channels, frames, height, width))
