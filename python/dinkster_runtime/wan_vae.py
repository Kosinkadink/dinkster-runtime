"""Wan 2.1 and Wan 2.2 VAE decoding over host float32 buffers.

The decoder takes its device and host memory from the runtime's shared pool. A caller
passes no memory figure and needs no Torch.
"""

from __future__ import annotations

import ctypes
import weakref
from functools import cache
from math import prod
from pathlib import Path
from threading import Lock

from .patcher import (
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


@cache
def _ffi() -> ctypes.CDLL:
    lib = _get_ffi()
    size, handle, path = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p
    signatures = {
        "dk_wan_video_vae_create": ([handle, path], handle),
        "dk_wan_video_vae_destroy": ([handle], None),
        "dk_wan_video_vae_latent_channels": ([handle], size),
        "dk_wan_video_vae_decoded_shape": (
            [handle, size, size, size, ctypes.POINTER(size * 4)], ctypes.c_int32
        ),
        "dk_wan_video_vae_decode_f32": (
            [handle, _FLOATS, size, size, size, _FLOATS, size], ctypes.c_int32
        ),
        "dk_wan_video_vae_park": ([handle], size),
        "dk_wan_video_vae_mapped_bytes": ([handle], size),
        "dk_wan_video_vae_weight_owners": ([handle], handle),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    return lib


class DinksterWanVideoVae:
    """Decode video and single-frame latents with the runtime's Wan VAE. A grant that
    loads or runs it declares the checkpoint as `wan.video_decoder` with the
    `[frames, height, width]` of the latent the call decodes."""

    def __init__(
        self, backend: DinksterBackend, checkpoint_path: str | Path, *,
        grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _ffi()
        self._lock = Lock()
        self.backend = backend
        self._handle = _load(
            self._lib, "wan_video_vae", grant, backend._handle, str(checkpoint_path).encode()
        )
        self.latent_channels = int(self._lib.dk_wan_video_vae_latent_channels(self._handle))
        self._weight_owners = self._lib.dk_wan_video_vae_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.dk_wan_video_vae_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    @property
    def mapped_vmm_bytes(self) -> int:
        with self._lock:
            return self._lib.dk_wan_video_vae_mapped_bytes(self._handle) if self._handle else 0

    def decode(self, latent: memoryview, *, grant: ManagedGrant | None = None) -> memoryview:
        """Decode one `[z, frames, height, width]` latent in the VAE's own space to owned
        `[3, F, H, W]` pixels in `[-1, 1]`. One latent frame decodes to one frame, and
        every latent frame after the first to four. A VAE loaded with `grant=` decodes
        for a call that passes its own."""
        if latent.ndim != 4 or not all(latent.shape) or latent.shape[0] != self.latent_channels:
            raise ValueError(
                f"Expected a nonempty [{self.latent_channels}, frames, height, width] latent, "
                f"got {latent.shape}"
            )
        source = _f32_input(latent)
        _, frames, height, width = latent.shape
        with self._lock:
            shape = (ctypes.c_size_t * 4)()
            if self._lib.dk_wan_video_vae_decoded_shape(self._handle, frames, height, width, shape):
                _raise_last_err(self._lib, "dk_wan_video_vae_decoded_shape")
            video = (ctypes.c_float * prod(shape))()
            _bind(self._lib, "wan_video_vae", grant, self._handle)
            if self._lib.dk_wan_video_vae_decode_f32(
                self._handle, source, frames, height, width, video, len(video)
            ):
                _raise_last_err(self._lib, "dk_wan_video_vae_decode_f32")
        return memoryview(video).cast("B").cast("f", tuple(shape))

    def park_to_host(self) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_wan_video_vae_park(self._handle)
            if freed == _FAILED:
                _raise_last_err(self._lib, "dk_wan_video_vae_park")
            return freed
