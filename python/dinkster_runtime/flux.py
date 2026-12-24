"""Flux.1 [dev] text encoding, sampling and decoding over host float32 buffers.

Each stage takes its device and host memory from the runtime's shared pool. A caller
passes no memory figure and needs no Torch.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Callable
from functools import cache
from math import prod
from pathlib import Path
from threading import Lock

from .patcher import (
    _CANCEL_PROBE,
    _STEP_PROGRESS,
    DinksterBackend,
    ManagedGrant,
    _bind,
    _f32_input,
    _get_ffi,
    _load,
    _raise_last_err,
)

_FAILED = ctypes.c_size_t(-1).value
_FLOATS = ctypes.POINTER(ctypes.c_float)


class _Prompt(ctypes.Structure):
    _fields_ = [
        ("text", _FLOATS),
        ("text_len", ctypes.c_size_t),
        ("pooled", _FLOATS),
        ("pooled_len", ctypes.c_size_t),
        ("guidance", ctypes.c_float),
    ]


@cache
def _ffi() -> ctypes.CDLL:
    lib = _get_ffi()
    size, handle, path = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p
    signatures = {
        "dk_flux_route_supports": ([path], ctypes.c_int32),
        "dk_flux_sampler_create": ([ctypes.POINTER(handle), size, path], handle),
        "dk_flux_sample_f32": (
            [handle, ctypes.c_uint64, size, ctypes.c_float, path, ctypes.POINTER(_Prompt),
             ctypes.POINTER(_Prompt), size, size, _FLOATS, size, _CANCEL_PROBE, _STEP_PROGRESS],
            ctypes.c_int32,
        ),
        "dk_flux_text_encoder_create": ([handle, path, path], handle),
        "dk_flux_text_encoder_destroy": ([handle], None),
        "dk_flux_text_width": ([handle], size),
        "dk_flux_text_rows": ([handle, path], size),
        "dk_flux_text_encode": ([handle, path, _FLOATS, size, _FLOATS, size], ctypes.c_int32),
        "dk_flux_text_encoder_park": ([handle], size),
        "dk_flux_text_encoder_mapped_bytes": ([handle], size),
        "dk_flux_text_encoder_weight_owners": ([handle], handle),
        "dk_flux_vae_image_shape": (
            [handle, size, size, size, ctypes.POINTER(size * 4)], ctypes.c_int32
        ),
        "dk_flux_vae_decode_f32": (
            [handle, _FLOATS, size, size, size, _FLOATS, size], ctypes.c_int32
        ),
        "dk_flux_vae_park": ([handle], size),
        "dk_flux_vae_mapped_bytes": ([handle], size),
        "dk_flux_vae_weight_owners": ([handle], handle),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    return lib


def flux_route_supports(checkpoint: str | Path) -> bool:
    """Whether `DinksterFluxSampler` samples this diffusion checkpoint."""
    lib = _ffi()
    supported = lib.dk_flux_route_supports(str(checkpoint).encode())
    if supported < 0:
        _raise_last_err(lib, "dk_flux_route_supports")
    return bool(supported)


class DinksterFluxTextEncoder:
    """The CLIP-L and T5-XXL encoders of a Flux.1 prompt, tokenizers included."""

    POOLED_WIDTH = 768

    def __init__(
        self, backend: DinksterBackend, clip_path: str | Path, t5_path: str | Path, *,
        grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _ffi()
        self._lock = Lock()
        self.backend = backend
        self._handle = _load(
            self._lib, "flux_text_encoder", grant,
            backend._handle, str(clip_path).encode(), str(t5_path).encode(),
        )
        self._weight_owners = self._lib.dk_flux_text_encoder_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_flux_text_encoder_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    @property
    def mapped_vmm_bytes(self) -> int:
        with self._lock:
            return self._lib.dk_flux_text_encoder_mapped_bytes(self._handle) if self._handle else 0

    def bind(self, grant: ManagedGrant) -> None:
        """Run the calls this thread makes next under `grant`. Encoders loaded with
        `grant=` run only while the grant their caller bound is open."""
        with self._lock:
            _bind(self._lib, "flux_text_encoder", grant, self._handle)

    def encode(self, prompt: str) -> tuple[memoryview, memoryview]:
        """Return owned `[rows, width]` T5 states and the `[768]` CLIP-L pooled vector."""
        text = prompt.encode()
        with self._lock:
            width = self._lib.dk_flux_text_width(self._handle)
            rows = self._lib.dk_flux_text_rows(self._handle, text)
            if not rows:
                _raise_last_err(self._lib, "dk_flux_text_rows")
            states = (ctypes.c_float * (rows * width))()
            pooled = (ctypes.c_float * self.POOLED_WIDTH)()
            if self._lib.dk_flux_text_encode(
                self._handle, text, states, len(states), pooled, len(pooled)
            ):
                _raise_last_err(self._lib, "dk_flux_text_encode")
        return (
            memoryview(states).cast("B").cast("f", (rows, width)),
            memoryview(pooled).cast("B").cast("f"),
        )

    def park_to_host(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_flux_text_encoder_park(self._handle)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_flux_text_encoder_park")
            return freed


class DinksterFluxSampler:
    """Sample Flux.1 [dev] image latents on the host's assigned backends."""

    LATENT_CHANNELS = 16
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
            self._lib, "flux_sampler", grant, handles, len(handles), str(checkpoint_path).encode()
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

    def bind(self, grant: ManagedGrant) -> None:
        """Run the calls this thread makes next under `grant`. A sampler loaded with
        `grant=` runs only while the grant its caller bound is open."""
        with self._lock:
            _bind(self._lib, "diffusion", grant, self._handle)

    def mapped_bytes_by_rank(self) -> tuple[int, ...]:
        with self._lock:
            if not self._handle:
                return ()
            sizes = (ctypes.c_size_t * len(self.backends))()
            if self._lib.dk_diffusion_mapped_bytes(self._handle, sizes, len(sizes)):
                _raise_last_err(self._lib, "dk_diffusion_mapped_bytes")
            return tuple(sizes)

    def park_rank(self, rank: int) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_diffusion_park_rank(self._handle, rank)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_diffusion_park_rank")
            return freed

    def sample(
        self,
        positive: tuple[memoryview, memoryview, float],
        negative: tuple[memoryview, memoryview, float] | None,
        *,
        height: int,
        width: int,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> memoryview:
        """Denoise one `[1, 16, height, width]` latent from seeded noise on the simple
        schedule and return it in the VAE's own space.

        A prompt is its `[rows, 4096]` T5 states, `[768]` CLIP-L pooled vector and
        distilled guidance. `negative` is read only when `cfg` is not 1.
        """
        if min(height, width) < 1 or not 0 <= seed < 2**64:
            raise ValueError("Expected positive latent dimensions and a uint64 seed")

        def prompt(text: memoryview, pooled: memoryview, guidance: float) -> _Prompt:
            if text.ndim != 2 or not text.shape[0] or text.shape[1] != self.TEXT_WIDTH:
                raise ValueError(f"Expected nonempty [rows, {self.TEXT_WIDTH}] Flux text")
            rows, vector = _f32_input(text), _f32_input(pooled)
            return _Prompt(rows, len(rows), vector, len(vector), guidance)

        pos = prompt(*positive)
        neg = prompt(*negative) if negative is not None and cfg != 1 else None
        latent = (ctypes.c_float * (self.LATENT_CHANNELS * height * width))()
        probe_error: BaseException | None = None

        def check_cancelled() -> bool:
            nonlocal probe_error
            try:
                return cancelled is not None and cancelled()
            except BaseException as exc:
                # ctypes cannot propagate an exception across the callback boundary.
                probe_error = exc
                return True

        def report(step: int, total: int) -> bool:
            nonlocal probe_error
            try:
                if progress is not None:
                    progress(step, total)
                return True
            except BaseException as exc:
                probe_error = exc
                return False

        with self._lock:
            rc = self._lib.dk_flux_sample_f32(
                self._handle, seed, steps, cfg, sampler.encode(),
                ctypes.byref(pos), ctypes.byref(neg) if neg is not None else None,
                height, width, latent, len(latent),
                _CANCEL_PROBE(check_cancelled) if cancelled is not None else _CANCEL_PROBE(),
                _STEP_PROGRESS(report) if progress is not None else _STEP_PROGRESS(),
            )
            if probe_error is not None:
                raise probe_error
            if rc != 0:
                _raise_last_err(self._lib, "dk_flux_sample_f32")
        return memoryview(latent).cast("B").cast("f", (1, self.LATENT_CHANNELS, height, width))


class DinksterFluxVae:
    """Decode Flux.1 image latents with the runtime's AutoencoderKL."""

    def __init__(
        self, backend: DinksterBackend, checkpoint_path: str | Path, *,
        grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _ffi()
        self._lock = Lock()
        self.backend = backend
        self._handle = _load(
            self._lib, "vae_engine", grant, backend._handle, str(checkpoint_path).encode()
        )
        self._weight_owners = self._lib.dk_flux_vae_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_vae_engine_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    @property
    def mapped_vmm_bytes(self) -> int:
        with self._lock:
            return self._lib.dk_flux_vae_mapped_bytes(self._handle) if self._handle else 0

    def bind(self, grant: ManagedGrant) -> None:
        """Run the calls this thread makes next under `grant`. A VAE loaded with `grant=`
        runs only while the grant its caller bound is open."""
        with self._lock:
            _bind(self._lib, "vae_engine", grant, self._handle)

    def decode(self, latent: memoryview) -> memoryview:
        """Decode `[n, z, h, w]` latents in the VAE's own space to owned `[n, 3, H, W]`
        pixels in `[-1, 1]`."""
        if latent.ndim != 4 or not all(latent.shape):
            raise ValueError(f"Expected a nonempty [n, z, h, w] latent, got {latent.shape}")
        source = _f32_input(latent)
        n, _, height, width = latent.shape
        with self._lock:
            shape = (ctypes.c_size_t * 4)()
            if self._lib.dk_flux_vae_image_shape(self._handle, n, height, width, shape):
                _raise_last_err(self._lib, "dk_flux_vae_image_shape")
            image = (ctypes.c_float * prod(shape))()
            if self._lib.dk_flux_vae_decode_f32(
                self._handle, source, n, height, width, image, len(image)
            ):
                _raise_last_err(self._lib, "dk_flux_vae_decode_f32")
        return memoryview(image).cast("B").cast("f", tuple(shape))

    def park_to_host(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_flux_vae_park(self._handle)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_flux_vae_park")
            return freed
