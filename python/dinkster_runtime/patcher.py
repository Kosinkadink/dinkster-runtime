"""Drop-in `ModelPatcher` bridge enabling unmodified `dinkster-inference` and `dinkster-nodes`
workflows (`CFGGuider`, `KSampler`, `EasyCache`, `LazyCache`, `BlockSparseAttention`,
`ContextWindowsManual`, `MiniMaxH3ImageToVideo`, `MiniMaxH3AddGuide`, `MiniMaxH3ReferenceToVideo`)
to execute directly on `dinkster-runtime` with zero PyTorch DiT VRAM residency."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from math import prod
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

_LIB_CACHE: ctypes.CDLL | None = None
_DINKSTER_HOOK_REF_PATHS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()


_POOL_USES = (
    "weights_bytes", "weight_ring_bytes", "workspace_bytes", "library_bytes",
    "exportable_bytes", "unclassified_bytes",
)


class _PoolResidency(ctypes.Structure):
    _fields_ = [
        ("device_uuid", ctypes.c_ubyte * 16),
        ("revision", ctypes.c_uint64),
        ("host_pool", ctypes.c_uint64),
        ("host_bytes", ctypes.c_uint64),
        ("device_pool", ctypes.c_uint64),
        ("held", ctypes.c_uint64 * len(_POOL_USES)),
        ("spare_bytes", ctypes.c_uint64),
        ("shared_context_bytes", ctypes.c_uint64),
    ]


def _find_ffi_library() -> Path:
    from .client import _auto_configure_cublaslt_env

    _auto_configure_cublaslt_env()
    pkg_dir = Path(__file__).resolve().parent
    bundled_tok = pkg_dir / "assets" / "tokenizer"
    if bundled_tok.is_dir():
        os.environ.setdefault("DK_TOKENIZER_DIR", str(bundled_tok))

    env_path = os.environ.get("DINKSTER_FFI_LIB")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    prefix = "" if sys.platform == "win32" else "lib"
    lib_name = f"{prefix}dinkster_ffi{ext}"

    candidates: list[Path] = [
        pkg_dir / "_bin" / lib_name,
        pkg_dir / lib_name,
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / lib_name)

    repo_root = pkg_dir.parents[1]
    candidates.append(repo_root / "target" / "release" / lib_name)
    candidates.append(repo_root.parent / "target" / "release" / lib_name)

    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        f"Could not locate {lib_name}. Build with `cargo build --release -p dinkster-ffi` "
        f"or set DINKSTER_FFI_LIB=/path/to/{lib_name}."
    )


_HOST_RECLAIM_FN = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_size_t)
_CANCEL_PROBE = ctypes.CFUNCTYPE(ctypes.c_bool)
_STEP_PROGRESS = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_size_t, ctypes.c_size_t)
_DISPATCH = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p)


class _H3Image(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("length", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
        ("width", ctypes.c_size_t),
        ("ticks", ctypes.c_size_t),
        ("prune_ratio", ctypes.c_float),
    ]


class _H3Audio(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_float)), ("length", ctypes.c_size_t)]


class _H3Prompt(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("length", ctypes.c_size_t),
        ("tags", ctypes.c_char_p),
        ("tag_count", ctypes.c_size_t),
        ("images", ctypes.POINTER(_H3Image)),
        ("image_count", ctypes.c_size_t),
        ("audio", ctypes.POINTER(_H3Audio)),
        ("audio_count", ctypes.c_size_t),
    ]


class _FrameGuide(ctypes.Structure):
    _fields_ = [
        ("frame", ctypes.c_size_t),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("length", ctypes.c_size_t),
    ]


class _H3Control(ctypes.Structure):
    _fields_ = [
        ("checkpoint", ctypes.c_char_p),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("length", ctypes.c_size_t),
        ("channels", ctypes.c_size_t),
        ("strength", ctypes.c_float),
        ("start", ctypes.c_float),
        ("end", ctypes.c_float),
    ]


# Rust shares the callback across a device pool. A sibling backend or an
# in-flight allocation can outlive the Python handle that installed it.
_RECLAIM_CALLBACKS: dict[int, Any] = {}
_RECLAIM_OWNERS: weakref.WeakValueDictionary[int, DinksterBackend] = weakref.WeakValueDictionary()


def _device_reclaimer(ordinal: int) -> Any:
    def guarded(nbytes: int) -> int:
        owner = _RECLAIM_OWNERS.get(ordinal)
        if owner is None or not owner._handle:
            return 0
        try:
            return max(int(owner._host_reclaim(int(nbytes))), 0)
        except Exception:
            logging.exception("dinkster-runtime: freeing the application's device memory failed")
            return 0

    return _RECLAIM_CALLBACKS.setdefault(ordinal, _HOST_RECLAIM_FN(guarded))


def _get_ffi() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(_find_ffi_library()))

    lib.dk_last_error_message.argtypes = []
    lib.dk_last_error_message.restype = ctypes.c_char_p

    lib.dk_backend_create.argtypes = [ctypes.c_size_t]
    lib.dk_backend_create.restype = ctypes.c_void_p

    lib.dk_backend_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_backend_destroy.restype = None

    lib.dk_backend_peak_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_backend_peak_vram_bytes.restype = ctypes.c_size_t

    lib.dk_backend_allocated_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_backend_allocated_vram_bytes.restype = ctypes.c_size_t

    lib.dk_backend_hardware_delta_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_backend_hardware_delta_bytes.restype = ctypes.c_size_t

    lib.dk_backend_set_host_reclaimer.argtypes = [ctypes.c_void_p, _HOST_RECLAIM_FN]
    lib.dk_backend_set_host_reclaimer.restype = None

    lib.dk_read_file_ahead.argtypes = [ctypes.c_char_p]
    lib.dk_read_file_ahead.restype = None

    lib.dk_backend_reclaim_vram.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dk_backend_reclaim_vram.restype = ctypes.c_size_t
    if hasattr(lib, "dk_backend_resize_budget"):
        lib.dk_backend_resize_budget.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.dk_backend_resize_budget.restype = ctypes.c_size_t
    if hasattr(lib, "dk_h3_frame_weight_owners"):
        lib.dk_h3_frame_encoder_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.dk_h3_frame_encoder_create.restype = ctypes.c_void_p
        lib.dk_h3_frame_weight_owners.argtypes = [ctypes.c_void_p]
        lib.dk_h3_frame_weight_owners.restype = ctypes.c_void_p
    if hasattr(lib, "dk_h3_audio_weight_owners"):
        lib.dk_h3_audio_weight_owners.argtypes = [ctypes.c_void_p]
        lib.dk_h3_audio_weight_owners.restype = ctypes.c_void_p
    if hasattr(lib, "dk_host_admit"):
        lib.dk_diffusion_factor_owners.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.dk_diffusion_factor_owners.restype = ctypes.c_void_p
        lib.dk_diffusion_mapped_bytes.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
        lib.dk_diffusion_mapped_bytes.restype = ctypes.c_int32
        lib.dk_diffusion_park_rank.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.dk_diffusion_park_rank.restype = ctypes.c_size_t
        lib.dk_qwen3vl_mapped_vmm_bytes.argtypes = [ctypes.c_void_p]
        lib.dk_qwen3vl_mapped_vmm_bytes.restype = ctypes.c_size_t
        for fn in (lib.dk_diffusion_weight_owners, lib.dk_qwen3vl_weight_owners, lib.dk_qwen3vl_vision_owners):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_void_p
        for fn in (lib.dk_weight_owners_destroy, lib.dk_host_admission_release):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None
        lib.dk_host_admission_loaded.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
        ]
        lib.dk_host_admission_loaded.restype = ctypes.c_size_t
        lib.dk_host_weight_bytes_by_group.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
        ]
        lib.dk_host_weight_bytes_by_group.restype = None
        lib.dk_host_admit.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.dk_host_admit.restype = ctypes.c_void_p
        lib.dk_host_demand.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.dk_host_demand.restype = ctypes.c_int32
    if hasattr(lib, "dk_managed_grant_open"):
        grant, handle, path, size = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        owners = ctypes.POINTER(ctypes.c_void_p)
        signatures = {
            "grant_open": ([path, owners, size, owners, size, ctypes.POINTER(size)], grant),
            "grant_loaded": ([grant, owners, size], size),
            "grant_assign_device": ([grant, handle, size], size),
            "grant_close": ([grant], None),
            "flux_sampler_create": ([grant, ctypes.POINTER(handle), size, path], handle),
            "wan_sampler_create": ([grant, ctypes.POINTER(handle), size, path], handle),
            "h3_sampler_create": ([grant, ctypes.POINTER(handle), size, path, path], handle),
            "diffusion_add_replica": ([grant, handle, handle], ctypes.c_int32),
            "flux_text_encoder_create": ([grant, handle, path, path], handle),
            "qwen3vl_encoder_create_on_backends": (
                [grant, ctypes.POINTER(handle), size, path, path], handle
            ),
            "llm_engine_create_on_backends": (
                [grant, ctypes.POINTER(handle), size, path, path, size, size, ctypes.c_float],
                handle,
            ),
        }
        for stage in ("vae_engine", "qwen3vl_encoder", "h3_frame_encoder",
                      "minimax_video_vae", "minimax_audio_vae", "wan_text_encoder",
                      "wan_video_vae"):
            signatures[f"{stage}_create"] = ([grant, handle, path], handle)
        for stage in ("diffusion", "flux_text_encoder", "vae_engine", "qwen3vl_encoder",
                      "minimax_video_vae", "minimax_audio_vae", "wan_text_encoder",
                      "wan_video_vae", "llm_engine"):
            signatures[f"{stage}_bind"] = ([grant, handle], ctypes.c_int32)
        for name, (argtypes, restype) in signatures.items():
            function = getattr(lib, f"dk_managed_{name}")
            function.argtypes = argtypes
            function.restype = restype

    lib.dk_backend_reset_peak_stats.argtypes = [ctypes.c_void_p]
    lib.dk_backend_reset_peak_stats.restype = None

    lib.dk_backend_pool_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.dk_backend_pool_stats.restype = ctypes.c_size_t

    if hasattr(lib, "dk_backend_pool_residency"):
        lib.dk_backend_pool_residency.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PoolResidency), ctypes.c_size_t]
        lib.dk_backend_pool_residency.restype = ctypes.c_int32
        lib.dk_idle_context_bytes.argtypes = [ctypes.c_int32]
        lib.dk_idle_context_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "dk_last_process_vram_bytes"):
        lib.dk_last_process_vram_bytes.argtypes = [ctypes.c_int32]
        lib.dk_last_process_vram_bytes.restype = ctypes.c_size_t

    if hasattr(lib, "dk_backend_memory_telemetry"):
        lib.dk_backend_memory_telemetry.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.dk_backend_memory_telemetry.restype = ctypes.c_size_t

    if hasattr(lib, "dk_host_ram_pool_stats"):
        lib.dk_host_ram_pool_set_cap_bytes.argtypes = [ctypes.c_size_t]
        lib.dk_host_ram_pool_set_cap_bytes.restype = None
        lib.dk_host_ram_pool_set_high_ram.argtypes = [ctypes.c_int32]
        lib.dk_host_ram_pool_set_high_ram.restype = None
        lib.dk_host_ram_pool_reset_stats.argtypes = []
        lib.dk_host_ram_pool_reset_stats.restype = None
        lib.dk_host_ram_pool_stats.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
        lib.dk_host_ram_pool_stats.restype = ctypes.c_int32
    if hasattr(lib, "dk_host_ram_pool_release"):
        lib.dk_host_ram_pool_set_headroom_bytes.argtypes = [ctypes.c_size_t]
        lib.dk_host_ram_pool_set_headroom_bytes.restype = None
        lib.dk_host_ram_pool_release.argtypes = [ctypes.c_size_t]
        lib.dk_host_ram_pool_release.restype = ctypes.c_size_t
    if hasattr(lib, "dk_host_ram_pool_announce_load_bytes"):
        lib.dk_host_ram_pool_announce_load_bytes.argtypes = [ctypes.c_size_t]
        lib.dk_host_ram_pool_announce_load_bytes.restype = None

    if hasattr(lib, "dk_report_inproc_external_vram_bytes"):
        lib.dk_report_inproc_external_vram_bytes.argtypes = [ctypes.c_int32, ctypes.c_size_t]
        lib.dk_report_inproc_external_vram_bytes.restype = None

    if hasattr(lib, "dk_flush_async_host_decommits"):
        lib.dk_flush_async_host_decommits.argtypes = []
        lib.dk_flush_async_host_decommits.restype = None

    lib.dk_h3_engine_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.dk_h3_engine_create.restype = ctypes.c_void_p

    lib.dk_h3_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_h3_engine_destroy.restype = None

    lib.dk_h3_engine_num_resident.argtypes = [ctypes.c_void_p]
    lib.dk_h3_engine_num_resident.restype = ctypes.c_size_t

    lib.dk_h3_prehoist_sigmas.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_h3_prehoist_sigmas.restype = ctypes.c_int32

    lib.dk_h3_refine_text.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dk_h3_refine_text.restype = ctypes.c_int32

    lib.dk_h3_refine_text_standalone.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dk_h3_refine_text_standalone.restype = ctypes.c_int32

    lib.dk_h3_refine_text_with_hooks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dk_h3_refine_text_with_hooks.restype = ctypes.c_int32

    lib.dk_h3_set_static_lora_merge.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_h3_set_static_lora_merge.restype = ctypes.c_int32

    lib.dk_h3_clear_static_lora_merge.argtypes = [ctypes.c_void_p]
    lib.dk_h3_clear_static_lora_merge.restype = ctypes.c_int32

    lib.dk_h3_forward_velocity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dk_h3_forward_velocity.restype = ctypes.c_int32

    lib.dk_h3_forward_velocity_device.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.dk_h3_forward_velocity_device.restype = ctypes.c_int32

    lib.dk_ltx2_engine_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_char_p,
    ]
    lib.dk_ltx2_engine_create.restype = ctypes.c_void_p

    lib.dk_ltx2_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_ltx2_engine_destroy.restype = None

    lib.dk_ltx2_engine_num_resident.argtypes = [ctypes.c_void_p]
    lib.dk_ltx2_engine_num_resident.restype = ctypes.c_size_t
    lib.dk_ltx2_mapped_vmm_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_ltx2_mapped_vmm_bytes.restype = ctypes.c_size_t
    lib.dk_ltx2_is_parked.argtypes = [ctypes.c_void_p]
    lib.dk_ltx2_is_parked.restype = ctypes.c_int32
    lib.dk_ltx2_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_ltx2_park_to_host.restype = ctypes.c_int32
    lib.dk_ltx2_resume_on_gpu.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_ltx2_resume_on_gpu.restype = ctypes.c_int32

    lib.dk_ltx2_prehoist_sigmas.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_ltx2_prehoist_sigmas.restype = ctypes.c_int32

    lib.dk_ltx2_preprocess_text.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_ltx2_preprocess_text.restype = ctypes.c_int32

    lib.dk_ltx2_preprocess_text_standalone.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_ltx2_preprocess_text_standalone.restype = ctypes.c_int32

    lib.dk_ltx2_forward_velocity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dk_ltx2_forward_velocity.restype = ctypes.c_int32

    lib.dk_ltx2_forward_velocity_device.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.dk_ltx2_forward_velocity_device.restype = ctypes.c_int32
    lib.dk_ltx2_forward_velocity_device_lanes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.dk_ltx2_forward_velocity_device_lanes.restype = ctypes.c_int32

    lib.dk_llm_engine_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
    ]
    lib.dk_llm_engine_create.restype = ctypes.c_void_p
    lib.dk_llm_engine_create_on_backends.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_char_p,
        *lib.dk_llm_engine_create.argtypes[1:],
    ]
    lib.dk_llm_engine_create_on_backends.restype = ctypes.c_void_p
    lib.dk_llm_estimate_generation.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_char_p,
        ctypes.c_bool, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.dk_llm_estimate_generation.restype = ctypes.c_int32

    lib.dk_llm_engine_resident_ram_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_llm_engine_resident_ram_bytes.restype = ctypes.c_size_t
    lib.dk_llm_engine_dispatch.argtypes = [ctypes.c_void_p]
    lib.dk_llm_engine_dispatch.restype = ctypes.c_char_p
    lib.dk_llm_engine_mapped_bytes_by_device.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t
    ]
    lib.dk_llm_engine_mapped_bytes_by_device.restype = ctypes.c_size_t
    lib.dk_llm_engine_weight_owners.argtypes = [ctypes.c_void_p]
    lib.dk_llm_engine_weight_owners.restype = ctypes.c_void_p
    lib.dk_llm_engine_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_llm_engine_park_to_host.restype = ctypes.c_int32

    lib.dk_llm_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_llm_engine_destroy.restype = None

    lib.dk_llm_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.dk_llm_generate.restype = ctypes.c_int32
    lib.dk_llm_generate_with_penalties.argtypes = lib.dk_llm_generate.argtypes + [ctypes.c_float] * 3
    lib.dk_llm_generate_with_penalties.restype = ctypes.c_int32

    # ConvUNet (`SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`) + Native `AnimateDiff-Evolved`
    lib.dk_unet_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_unet_engine_create.restype = ctypes.c_void_p

    lib.dk_unet_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_unet_engine_destroy.restype = None

    lib.dk_unet_reset_step_state.argtypes = [ctypes.c_void_p]
    lib.dk_unet_reset_step_state.restype = None

    lib.dk_unet_detach_animatediff.argtypes = [ctypes.c_void_p]
    lib.dk_unet_detach_animatediff.restype = None

    lib.dk_unet_attach_animatediff.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.dk_unet_attach_animatediff.restype = ctypes.c_int32

    lib.dk_unet_forward_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_unet_forward_device.restype = ctypes.c_int32

    # AutoencoderKL 2D VAE (`SD1.5`, `SDXL`, `Flux.1`)
    lib.dk_vae_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_vae_engine_create.restype = ctypes.c_void_p

    lib.dk_vae_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_vae_engine_destroy.restype = None

    lib.dk_vae_z_channels.argtypes = [ctypes.c_void_p]
    lib.dk_vae_z_channels.restype = ctypes.c_size_t

    lib.dk_vae_decode_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_vae_decode_device.restype = ctypes.c_int32

    lib.dk_vae_encode_host_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dk_vae_encode_host_f32.restype = ctypes.c_int32

    # Flux MMDiT (`Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`)
    lib.dk_flux_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_flux_engine_create.restype = ctypes.c_void_p

    lib.dk_flux_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_flux_engine_destroy.restype = None

    lib.dk_flux_engine_num_resident.argtypes = [ctypes.c_void_p]
    lib.dk_flux_engine_num_resident.restype = ctypes.c_size_t

    lib.dk_flux_forward_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_flux_forward_device.restype = ctypes.c_int32

    # Wan 2.1 / 2.2 Cross-Attn DiT (`1.3B`, `5B TI2V`, `14B` T2V & I2V)
    lib.dk_wan_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_wan_engine_create.restype = ctypes.c_void_p

    lib.dk_wan_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_wan_engine_destroy.restype = None

    lib.dk_wan_engine_num_resident.argtypes = [ctypes.c_void_p]
    lib.dk_wan_engine_num_resident.restype = ctypes.c_size_t

    lib.dk_wan_forward_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_wan_forward_device.restype = ctypes.c_int32

    def _bind_stage1_ffi(pfx: str, has_window_plan: bool) -> None:
        fn_attach = getattr(lib, f"dk_{pfx}_attach_adapter_hooks")
        fn_attach.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
        fn_attach.restype = ctypes.c_int32

        fn_clear = getattr(lib, f"dk_{pfx}_clear_adapter_hooks")
        fn_clear.argtypes = [ctypes.c_void_p]
        fn_clear.restype = None

        fn_reset = getattr(lib, f"dk_{pfx}_reset_hook_schedules")
        fn_reset.argtypes = [ctypes.c_void_p]
        fn_reset.restype = None

        fn_upd = getattr(lib, f"dk_{pfx}_update_hook_step_scales")
        fn_upd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn_upd.restype = ctypes.c_int32

        fn_exp = getattr(lib, f"dk_{pfx}_set_explicit_hook_strengths")
        fn_exp.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn_exp.restype = ctypes.c_int32

        fn_mapped = getattr(lib, f"dk_{pfx}_mapped_vmm_bytes")
        fn_mapped.argtypes = [ctypes.c_void_p]
        fn_mapped.restype = ctypes.c_size_t

        fn_parked = getattr(lib, f"dk_{pfx}_is_parked")
        fn_parked.argtypes = [ctypes.c_void_p]
        fn_parked.restype = ctypes.c_int32

        fn_park = getattr(lib, f"dk_{pfx}_park_to_host")
        fn_park.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        fn_park.restype = ctypes.c_int32

        fn_resume = getattr(lib, f"dk_{pfx}_resume_on_gpu")
        fn_resume.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        fn_resume.restype = ctypes.c_int32

        if has_window_plan:
            fn_swp = getattr(lib, f"dk_{pfx}_set_window_plan")
            fn_swp.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fn_swp.restype = ctypes.c_int32

            fn_cwp = getattr(lib, f"dk_{pfx}_clear_window_plan")
            fn_cwp.argtypes = [ctypes.c_void_p]
            fn_cwp.restype = None

    _bind_stage1_ffi("h3", False)
    _bind_stage1_ffi("unet", True)
    _bind_stage1_ffi("flux", True)
    _bind_stage1_ffi("wan", True)

    # Multi-GPU Workgroup & LLM TP/PP bindings
    lib.dk_cuda_visible_device_count.argtypes = []
    lib.dk_cuda_visible_device_count.restype = ctypes.c_size_t

    lib.dk_backend_create_on_device.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.dk_backend_create_on_device.restype = ctypes.c_void_p

    lib.dk_mgpu_llm_engine_create.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.dk_mgpu_llm_engine_create.restype = ctypes.c_void_p
    lib.dk_mgpu_llm_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_mgpu_llm_engine_destroy.restype = None
    lib.dk_mgpu_llm_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.dk_mgpu_llm_generate.restype = ctypes.c_int32

    for family in ("flux", "wan", "diffusion"):
        suffix = "with_adapters" if family == "diffusion" else "on_backends"
        create = getattr(lib, f"dk_mgpu_{family}_engine_create_{suffix}")
        args = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_char_p]
        if family == "diffusion":
            args.append(ctypes.c_char_p)
        create.argtypes = args
        create.restype = ctypes.c_void_p
        destroy = getattr(lib, f"dk_mgpu_{family}_engine_destroy")
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = None
    for family in ("flux", "wan"):
        windows = getattr(lib, f"dk_mgpu_{family}_set_window_plan")
        windows.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        windows.restype = ctypes.c_int32
    lib.dk_diffusion_add_replica.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.dk_diffusion_add_replica.restype = ctypes.c_int32
    lib.dk_diffusion_sampling_devices.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t), _DISPATCH
    ]
    lib.dk_diffusion_sampling_devices.restype = ctypes.c_size_t
    sizes = ctypes.POINTER(ctypes.c_size_t)
    lib.dk_diffusion_weight_ranges.argtypes = [ctypes.c_void_p, sizes, sizes, sizes, ctypes.c_size_t]
    lib.dk_diffusion_weight_ranges.restype = ctypes.c_size_t
    lib.dk_sampling_dispatched_ranks.argtypes = [sizes, ctypes.c_size_t]
    lib.dk_sampling_dispatched_ranks.restype = ctypes.c_size_t
    lib.dk_text_encoder_devices.argtypes = lib.dk_diffusion_sampling_devices.argtypes
    lib.dk_text_encoder_devices.restype = ctypes.c_size_t
    floats = ctypes.POINTER(ctypes.c_float)
    lib.dk_sample_conditioned_av_f32_with_events_v11.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_size_t, ctypes.c_float,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(_H3Prompt), ctypes.POINTER(_H3Prompt),
        ctypes.POINTER(_FrameGuide), ctypes.c_size_t,
        ctypes.POINTER(_H3Control), ctypes.c_size_t,
        floats, ctypes.c_size_t, floats, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        floats, ctypes.c_size_t, floats, ctypes.c_size_t, _CANCEL_PROBE, _STEP_PROGRESS, _DISPATCH,
    ]
    lib.dk_sample_conditioned_av_f32_with_events_v11.restype = ctypes.c_int32
    lib.dk_sample_conditioned_av_f32_with_events_v12.argtypes = [
        *lib.dk_sample_conditioned_av_f32_with_events_v11.argtypes, floats, ctypes.c_size_t,
    ]
    lib.dk_sample_conditioned_av_f32_with_events_v12.restype = ctypes.c_int32
    lib.dk_mgpu_flux_forward_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_mgpu_flux_forward_f32.restype = ctypes.c_int32

    lib.dk_mgpu_wan_forward_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_mgpu_wan_forward_f32.restype = ctypes.c_int32

    lib.dk_flux_set_pv_skip_eps.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float]
    lib.dk_flux_set_pv_skip_eps.restype = ctypes.c_int32
    lib.dk_flux_read_pv_skip_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dk_flux_read_pv_skip_stats.restype = ctypes.c_int32

    lib.dk_wan_set_pv_skip_eps.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float]
    lib.dk_wan_set_pv_skip_eps.restype = ctypes.c_int32
    lib.dk_wan_read_pv_skip_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dk_wan_read_pv_skip_stats.restype = ctypes.c_int32

    lib.dk_minimax_image_vae_decode_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_minimax_image_vae_decode_f32.restype = ctypes.c_int32

    # Absent from a library built before the audio VAE decoder had an engine of its own.
    if hasattr(lib, "dk_minimax_audio_vae_create"):
        lib.dk_minimax_audio_vae_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.dk_minimax_audio_vae_create.restype = ctypes.c_void_p
        lib.dk_minimax_audio_vae_destroy.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_audio_vae_destroy.restype = None
        lib.dk_minimax_audio_vae_decode_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.dk_minimax_audio_vae_decode_f32.restype = ctypes.c_int32
        lib.dk_minimax_audio_vae_mapped_vmm_bytes.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_audio_vae_mapped_vmm_bytes.restype = ctypes.c_size_t
        lib.dk_minimax_audio_vae_is_parked.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_audio_vae_is_parked.restype = ctypes.c_int32
        lib.dk_minimax_audio_vae_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.dk_minimax_audio_vae_park_to_host.restype = ctypes.c_int32
    # Absent from a library built before the video VAE decoder had an engine of its own.
    if hasattr(lib, "dk_minimax_video_vae_create"):
        lib.dk_minimax_video_vae_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.dk_minimax_video_vae_create.restype = ctypes.c_void_p
        lib.dk_minimax_video_vae_destroy.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_video_vae_destroy.restype = None
        lib.dk_minimax_video_vae_output_shape.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.dk_minimax_video_vae_output_shape.restype = ctypes.c_int32
        lib.dk_minimax_video_vae_decode_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.dk_minimax_video_vae_decode_f32.restype = ctypes.c_int32
        lib.dk_minimax_video_vae_encode_frame_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.dk_minimax_video_vae_encode_frame_f32.restype = ctypes.c_int32
        lib.dk_minimax_video_vae_encode_f32.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        lib.dk_minimax_video_vae_encode_f32.restype = ctypes.c_int32
        lib.dk_minimax_video_vae_mapped_vmm_bytes.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_video_vae_mapped_vmm_bytes.restype = ctypes.c_size_t
        lib.dk_minimax_video_vae_is_parked.argtypes = [ctypes.c_void_p]
        lib.dk_minimax_video_vae_is_parked.restype = ctypes.c_int32
        lib.dk_minimax_video_vae_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.dk_minimax_video_vae_park_to_host.restype = ctypes.c_int32
    lib.dk_qwen3vl_encoder_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_qwen3vl_encoder_create.restype = ctypes.c_void_p
    lib.dk_qwen3vl_encoder_create_on_backends.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p
    ]
    lib.dk_qwen3vl_encoder_create_on_backends.restype = ctypes.c_void_p
    lib.dk_qwen3vl_encoder_dispatch.argtypes = [ctypes.c_void_p]
    lib.dk_qwen3vl_encoder_dispatch.restype = ctypes.c_char_p
    lib.dk_qwen3vl_mapped_bytes_by_device.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t
    ]
    lib.dk_qwen3vl_mapped_bytes_by_device.restype = ctypes.c_size_t
    lib.dk_qwen3vl_encoder_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_qwen3vl_encoder_destroy.restype = None
    lib.dk_qwen3vl_encoder_hidden_size.argtypes = [ctypes.c_void_p]
    lib.dk_qwen3vl_encoder_hidden_size.restype = ctypes.c_size_t
    lib.dk_qwen3vl_encoder_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_qwen3vl_encoder_encode.restype = ctypes.c_int32
    lib.dk_qwen3vl_encoder_encode_images.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_qwen3vl_encoder_encode_images.restype = ctypes.c_int32
    lib.dk_qwen3vl_encoder_cache_prefix.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
    ]
    lib.dk_qwen3vl_encoder_cache_prefix.restype = ctypes.c_void_p
    lib.dk_qwen3vl_prefix_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_qwen3vl_prefix_destroy.restype = None
    lib.dk_qwen3vl_encoder_encode_with_prefix.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_qwen3vl_encoder_encode_with_prefix.restype = ctypes.c_int32
    lib.dk_qwen3vl_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_qwen3vl_park_to_host.restype = ctypes.c_int32
    lib.dk_qwen3vl_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_qwen3vl_resume_on_gpu.restype = ctypes.c_int32

    # NextDiT (`Z-Image`, `Lumina2`, `OmniGen2`), `Qwen-Image`, `WanVAE`, `CLIP-L/G`, `T5`/`UMT5`
    lib.dk_nextdit_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_nextdit_engine_create.restype = ctypes.c_void_p
    lib.dk_nextdit_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_nextdit_engine_destroy.restype = None
    lib.dk_nextdit_forward_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.dk_nextdit_forward_device.restype = ctypes.c_int32
    lib.dk_nextdit_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_nextdit_park_to_host.restype = ctypes.c_int32
    lib.dk_nextdit_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_nextdit_resume_on_gpu.restype = ctypes.c_int32

    lib.dk_qwen_image_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_qwen_image_engine_create.restype = ctypes.c_void_p
    lib.dk_qwen_image_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_qwen_image_engine_destroy.restype = None
    lib.dk_qwen_image_forward_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_qwen_image_forward_device.restype = ctypes.c_int32
    lib.dk_qwen_image_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_qwen_image_park_to_host.restype = ctypes.c_int32
    lib.dk_qwen_image_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_qwen_image_resume_on_gpu.restype = ctypes.c_int32

    lib.dk_wan_vae_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_wan_vae_engine_create.restype = ctypes.c_void_p
    lib.dk_wan_vae_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_wan_vae_engine_destroy.restype = None
    lib.dk_wan_vae_z_dim.argtypes = [ctypes.c_void_p]
    lib.dk_wan_vae_z_dim.restype = ctypes.c_size_t
    lib.dk_wan_vae_patch_size.argtypes = [ctypes.c_void_p]
    lib.dk_wan_vae_patch_size.restype = ctypes.c_size_t
    lib.dk_wan_vae_decode_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_wan_vae_decode_device.restype = ctypes.c_int32
    lib.dk_wan_vae_encode_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_wan_vae_encode_device.restype = ctypes.c_int32
    lib.dk_wan_vae_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_wan_vae_park_to_host.restype = ctypes.c_int32
    lib.dk_wan_vae_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_wan_vae_resume_on_gpu.restype = ctypes.c_int32

    lib.dk_clip_text_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_clip_text_engine_create.restype = ctypes.c_void_p
    lib.dk_clip_text_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_clip_text_engine_destroy.restype = None
    lib.dk_clip_text_hidden_size.argtypes = [ctypes.c_void_p]
    lib.dk_clip_text_hidden_size.restype = ctypes.c_size_t
    lib.dk_clip_text_has_projection.argtypes = [ctypes.c_void_p]
    lib.dk_clip_text_has_projection.restype = ctypes.c_int32
    lib.dk_clip_text_encode_ids.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dk_clip_text_encode_ids.restype = ctypes.c_int32
    lib.dk_clip_text_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_clip_text_park_to_host.restype = ctypes.c_int32
    lib.dk_clip_text_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_clip_text_resume_on_gpu.restype = ctypes.c_int32

    lib.dk_t5_encoder_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_t5_encoder_create.restype = ctypes.c_void_p
    lib.dk_t5_encoder_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_t5_encoder_destroy.restype = None
    lib.dk_t5_encoder_hidden_size.argtypes = [ctypes.c_void_p]
    lib.dk_t5_encoder_hidden_size.restype = ctypes.c_size_t
    lib.dk_t5_encoder_is_umt5.argtypes = [ctypes.c_void_p]
    lib.dk_t5_encoder_is_umt5.restype = ctypes.c_int32
    lib.dk_t5_encoder_encode_ids.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dk_t5_encoder_encode_ids.restype = ctypes.c_int32
    lib.dk_t5_encoder_park_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.dk_t5_encoder_park_to_host.restype = ctypes.c_int32
    lib.dk_t5_encoder_resume_on_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_t5_encoder_resume_on_gpu.restype = ctypes.c_int32

    _LIB_CACHE = lib
    return lib


def _raise_last_err(lib: ctypes.CDLL, context: str) -> None:
    raw = lib.dk_last_error_message()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
    raise RuntimeError(f"dinkster-runtime ({context}): {msg}")


def _torch_dtype_code(dt: Any) -> int:
    import torch

    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    return -1


class DinksterBackend:
    """Hardware-policed CUDA VMM backend owned from Python."""

    def __init__(self, budget_gib: float = 24.0, device_ordinal: int = 0) -> None:
        self._lib = _get_ffi()
        self.budget_gib = float(budget_gib)
        self.device_ordinal = int(device_ordinal)
        budget_bytes = int(self.budget_gib * (1024**3))
        # Exclude Torch from both the opening baseline and later driver samples.
        self.sync_torch_inproc_vram()
        if self.device_ordinal == 0:
            self._handle = self._lib.dk_backend_create(budget_bytes)
        else:
            self._handle = self._lib.dk_backend_create_on_device(self.device_ordinal, budget_bytes)
        if not self._handle:
            _raise_last_err(self._lib, "dk_backend_create_on_device")

    def report_inproc_external_vram_bytes(self, nbytes: int) -> None:
        if hasattr(self._lib, "dk_report_inproc_external_vram_bytes"):
            self._lib.dk_report_inproc_external_vram_bytes(int(self.device_ordinal), max(int(nbytes), 0))

    def sync_torch_inproc_vram(self) -> int:
        """Keep Torch reservations out of the native CUDA context charge."""
        if not hasattr(self._lib, "dk_report_inproc_external_vram_bytes"):
            return 0
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return 0
        try:
            if not torch_mod.cuda.is_initialized():
                return 0
            reserved = int(torch_mod.cuda.memory_reserved(self.device_ordinal))
        except Exception:
            return 0
        # Aimdo tracks Torch's allocator and dynamic weight pages together.
        # Its Python total spans all GPUs; only exclude this device's share.
        aimdo = sys.modules.get("comfy_aimdo.control")
        if aimdo is not None and getattr(aimdo, "devctxs", None):
            context = aimdo.lib.get_devctx(self.device_ordinal)
            if context:
                reserved = max(reserved, aimdo.lib.get_total_vram_usage(context))
        self.report_inproc_external_vram_bytes(reserved)
        return reserved

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.sync_torch_inproc_vram()
            self._lib.dk_backend_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def peak_vmm_bytes(self) -> int:
        return int(self._lib.dk_backend_peak_vram_bytes(self._handle))

    @property
    def allocated_vmm_bytes(self) -> int:
        return int(self._lib.dk_backend_allocated_vram_bytes(self._handle))

    @staticmethod
    def idle_context_bytes(ordinal: int) -> int:
        return int(_get_ffi().dk_idle_context_bytes(ordinal))

    @staticmethod
    def last_process_vram_bytes(ordinal: int) -> int | None:
        """Read the last accounting sample without touching a live backend."""
        read = getattr(_get_ffi(), "dk_last_process_vram_bytes", None)
        if read is None:
            return None
        value = read(ordinal)
        return None if value == ctypes.c_size_t(-1).value else value

    @property
    def hardware_delta_bytes(self) -> int:
        return int(self._lib.dk_backend_hardware_delta_bytes(self._handle))

    def pool_residency(self) -> dict[str, int | str]:
        """Return native device and host pool charges, excluding external allocations.

        CPU device-pool allocations count as RAM separately from the host pool.
        Group GPUs across workers by UUID. Within a worker keep the newest
        revision per pool, counting the host pool once across all devices.
        Device bytes include spares and all six usage categories. Add the
        shared context charge once per device for the worker footprint.
        """
        if not hasattr(self._lib, "dk_backend_pool_residency"):
            raise RuntimeError("The native library does not support pool residency")
        snap = _PoolResidency()
        rc = self._lib.dk_backend_pool_residency(self._handle, ctypes.byref(snap), ctypes.sizeof(snap))
        if rc == -2:
            raise RuntimeError("The backend could not identify a physical CUDA device")
        if rc != 0:
            raise RuntimeError(f"dk_backend_pool_residency failed: {rc}")
        return {
            "device_uuid": f"GPU-{uuid.UUID(bytes=bytes(snap.device_uuid))}" if any(snap.device_uuid) else "cpu",
            "revision": snap.revision,
            "host_pool": snap.host_pool,
            "host_bytes": snap.host_bytes,
            "device_pool": snap.device_pool,
            "device_bytes": sum(snap.held) + snap.spare_bytes,
            "shared_context_bytes": snap.shared_context_bytes,
            "spare_bytes": snap.spare_bytes,
            **dict(zip(_POOL_USES, snap.held)),
        }

    def pool_stats(self) -> dict[str, int]:
        """The state of the device memory pool this backend takes its memory from."""
        self.sync_torch_inproc_vram()
        names = (
            *_POOL_USES, "spare_bytes", "peak_bytes", "driver_calls", "refused", "reclaimed_bytes",
            "kernel_fallback_bytes", "free_bytes", "context_allocated_bytes",
        )
        values = (ctypes.c_uint64 * len(names))()
        count = int(self._lib.dk_backend_pool_stats(self._handle, values, len(names)))
        # A library built before `context_allocated_bytes` was added reports one value fewer.
        if count not in (len(names) - 1, len(names)):
            raise RuntimeError(f"dk_backend_pool_stats returned {count} values, expected {len(names)}")
        return dict(zip(names[:count], (int(v) for v in values)))

    def reset_peak_stats(self) -> None:
        self._lib.dk_backend_reset_peak_stats(self._handle)

    def memory_telemetry(self) -> dict[str, Any]:
        """Process VRAM includes other allocators and is None without a driver measurement."""
        if not hasattr(self._lib, "dk_backend_memory_telemetry"):
            return {}
        self.sync_torch_inproc_vram()
        names = (
            "wddm_mode_code",
            "is_integrated",
            "is_tcc",
            "local_budget_bytes",
            "local_usage_bytes",
            "nonlocal_budget_bytes",
            "nonlocal_spill_bytes",
            "free_hardware_vram_bytes",
            "pinned_host_bytes",
            "pinned_quota_bytes",
            "process_vram_bytes",
        )
        values = (ctypes.c_uint64 * len(names))()
        count = int(self._lib.dk_backend_memory_telemetry(self._handle, values, len(names)))
        if count < len(names) - 1:
            return {}
        out: dict[str, Any] = dict(zip(names, (int(v) for v in values)))
        if count < len(names) or out["process_vram_bytes"] == (1 << 64) - 1:
            out["process_vram_bytes"] = None
        mode_map = {0: "none", 1: "windows_d3dkmt", 2: "wsl2_dxg_d3dkmt"}
        out["wddm_mode"] = mode_map.get(int(out["wddm_mode_code"]), "none")
        return out

    def host_ram_pool_stats(self) -> dict[str, int]:
        """Process-wide Two-Tier HostRamPool telemetry across all shared weight arenas.

        `os_commit_avail_bytes` is what the process can still commit, and the largest
        `size_t` where the system sets no commit limit."""
        if not hasattr(self._lib, "dk_host_ram_pool_stats"):
            return {}
        names = (
            "held_host_bytes",
            "peak_held_host_bytes",
            "explicit_cap_bytes",
            "high_ram",
            "os_total_ram_bytes",
            "os_avail_ram_bytes",
            "tier1_unregistered_bytes",
            "tier2_evicted_bytes",
            "tier2_reloaded_bytes",
            "tier2_eviction_events",
            "tier2_reload_events",
        )
        if hasattr(self._lib, "dk_host_ram_pool_release"):
            names += ("headroom_bytes",)
        if hasattr(self._lib, "dk_host_admit"):
            # A library that does not report the last of these leaves them as they are:
            # nothing paged out, and no commit limit.
            names += ("required_host_bytes", "paged_out_host_bytes", "os_commit_avail_bytes")
        values = (ctypes.c_size_t * len(names))()
        if names[-1] == "os_commit_avail_bytes":
            values[-1] = ctypes.c_size_t(-1).value
        if int(self._lib.dk_host_ram_pool_stats(values, len(names))) != 0:
            raise RuntimeError("dk_host_ram_pool_stats failed")
        return dict(zip(names, (int(v) for v in values)))

    def set_host_ram_cap_bytes(self, cap_bytes: int | None) -> None:
        """Caps the host memory the runtime's pool counts, for the whole process; `None` or
        `0` is no cap. Under a cap no optional host copy of weights is made past it, and
        idle copies give way to work that must allocate. It does not limit that work: a
        backend that was never given a budget with `resize_budget` holds the blocks it
        streams on the host while it runs, whatever the cap. Call `resize_budget` to have
        a backend stage those blocks from the checkpoint and keep copies only within the
        cap."""
        if hasattr(self._lib, "dk_host_ram_pool_set_cap_bytes"):
            self._lib.dk_host_ram_pool_set_cap_bytes(int(cap_bytes or 0))

    def set_host_ram_headroom_bytes(self, headroom_bytes: int | None) -> None:
        """Sets how much host memory the runtime leaves available to the rest of the system;
        `None` returns to the platform's own floor."""
        if hasattr(self._lib, "dk_host_ram_pool_set_headroom_bytes"):
            self._lib.dk_host_ram_pool_set_headroom_bytes(int(headroom_bytes or 0))

    def release_host_ram(self, nbytes: int) -> int:
        """Gives `nbytes` of host memory back to the system from weights that are not in use
        and can be read from their checkpoint again. Returns the bytes freed."""
        if not hasattr(self._lib, "dk_host_ram_pool_release"):
            return 0
        return int(self._lib.dk_host_ram_pool_release(max(int(nbytes), 0)))

    def reset_host_ram_pool_stats(self) -> None:
        if hasattr(self._lib, "dk_host_ram_pool_reset_stats"):
            self._lib.dk_host_ram_pool_reset_stats()

    def set_host_reclaimer(self, reclaim: Any) -> None:
        """Sets what the backend calls when an allocation is refused while a model runs:
        `reclaim(nbytes)` frees device memory the application holds and returns the bytes freed.
        """
        self._host_reclaim = reclaim
        _RECLAIM_OWNERS[self.device_ordinal] = self
        self._lib.dk_backend_set_host_reclaimer(self._handle, _device_reclaimer(self.device_ordinal))

    def resize_budget(self, nbytes: int) -> int:
        """Apply a new total byte limit while idle, parking weights if needed."""
        if not 0 < nbytes <= ctypes.c_size_t(-1).value:
            raise ValueError("Expected a positive device budget in bytes")
        self.sync_torch_inproc_vram()
        limit = int(self._lib.dk_backend_resize_budget(self._handle, nbytes))
        if not limit:
            raise MemoryError(f"Cannot fit live device allocations in {nbytes} bytes")
        self.budget_gib = limit / (1024**3)
        return limit

    def reclaim_vram(self, nbytes: int) -> int:
        """Ask idle models to release VRAM, parking them if necessary.

        Returns net bytes returned to the driver by this call, excluding reusable pages.
        """
        self.sync_torch_inproc_vram()
        return int(self._lib.dk_backend_reclaim_vram(self._handle, max(0, int(nbytes))))


class _DinksterUnifiedEngineMixin:
    """Shared C-ABI mixin for zero-recalc `AdapterHookRuntime`, N-D `CompositeWindowPlan`,
    and zero-fragmentation `VramOrchestrator` stage parking/resuming."""

    _ffi_prefix: str = ""
    _supports_window_plan: bool = False

    def _init_unified_state(self) -> None:
        self._pending_adapter_hooks: list[dict[str, Any]] | None = None
        self._pending_static_lora_merge: tuple[str, list[dict[str, Any]]] | None = None
        self._pending_window_plan: dict[str, Any] | None = None
        self._last_matched_hook_sites: int = 0
        self._last_matched_merge_sites: int = 0

    def _apply_pending_unified_state(self) -> None:
        if getattr(self, "_pending_window_plan", None) is not None and self._supports_window_plan:
            plan = self._pending_window_plan
            self._pending_window_plan = None
            self.set_window_plan(plan)
        if getattr(self, "_pending_static_lora_merge", None) is not None and hasattr(self, "set_static_lora_merge"):
            m_mode, m_hooks = self._pending_static_lora_merge
            self._pending_static_lora_merge = None
            self.set_static_lora_merge(m_mode, m_hooks)
        if getattr(self, "_pending_adapter_hooks", None) is not None:
            hooks = self._pending_adapter_hooks
            self._pending_adapter_hooks = None
            self.attach_adapter_hooks(hooks)
        if getattr(self, "_pending_explicit_hook_strengths", None) is not None:
            strengths, b_lanes, lane_mults = self._pending_explicit_hook_strengths
            self._pending_explicit_hook_strengths = None
            self.set_explicit_hook_strengths(strengths, b_lanes=b_lanes, lane_mult_overrides=lane_mults)

    def _ensure_resumed_for_forward(self) -> None:
        be = getattr(self, "backend", None)
        if be is not None and hasattr(be, "sync_torch_inproc_vram"):
            be.sync_torch_inproc_vram()
        if getattr(self, "_handle", None) is not None and self.is_parked:
            # The same activation headroom the engines leave when they first place their blocks;
            # parking frees the scratch buffers too, and they are allocated again after this.
            self.resume_on_gpu(1280 << 20)

    def attach_adapter_hooks(self, hooks: list[dict[str, Any]]) -> int:
        if not hooks:
            self.clear_adapter_hooks()
            return 0
        if getattr(self, "_handle", None) is None:
            self._pending_adapter_hooks = list(hooks)
            return 0
        js_b = json.dumps(hooks).encode("utf-8")
        matched = ctypes.c_size_t(0)
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_attach_adapter_hooks")
        rc = fn(self._handle, js_b, ctypes.byref(matched))
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_attach_adapter_hooks")
        self._last_matched_hook_sites = int(matched.value)
        return self._last_matched_hook_sites

    def clear_adapter_hooks(self) -> None:
        self._pending_adapter_hooks = None
        self._pending_explicit_hook_strengths = None
        self._last_matched_hook_sites = 0
        if getattr(self, "_handle", None) is not None:
            getattr(self._lib, f"dk_{self._ffi_prefix}_clear_adapter_hooks")(self._handle)

    def reset_hook_schedules(self) -> None:
        if getattr(self, "_handle", None) is not None:
            getattr(self._lib, f"dk_{self._ffi_prefix}_reset_hook_schedules")(self._handle)

    def update_hook_step_scales(
        self,
        curr_sigma: float,
        max_sigma: float,
        b_lanes: int = 1,
        lane_mult_overrides: list[float] | None = None,
    ) -> int:
        if getattr(self, "_handle", None) is None:
            return 0
        if lane_mult_overrides:
            ov_arr = (ctypes.c_float * len(lane_mult_overrides))(*(float(v) for v in lane_mult_overrides))
            ov_ptr = ctypes.cast(ov_arr, ctypes.POINTER(ctypes.c_float))
            ov_len = len(lane_mult_overrides)
        else:
            ov_arr = None
            ov_ptr = ctypes.POINTER(ctypes.c_float)()
            ov_len = 0
        out_mask = ctypes.c_uint64(0)
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_update_hook_step_scales")
        rc = fn(
            self._handle,
            float(curr_sigma),
            float(max_sigma),
            int(b_lanes),
            ov_ptr,
            ov_len,
            ctypes.byref(out_mask),
        )
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_update_hook_step_scales")
        return int(out_mask.value)

    def set_explicit_hook_strengths(
        self,
        strengths: list[float],
        b_lanes: int = 1,
        lane_mult_overrides: list[float] | None = None,
    ) -> int:
        if getattr(self, "_handle", None) is None:
            self._pending_explicit_hook_strengths = (
                [float(v) for v in strengths],
                int(b_lanes),
                [float(v) for v in lane_mult_overrides] if lane_mult_overrides else None,
            )
            return 0
        if strengths:
            s_arr = (ctypes.c_float * len(strengths))(*(float(v) for v in strengths))
            s_ptr = ctypes.cast(s_arr, ctypes.POINTER(ctypes.c_float))
            s_len = len(strengths)
        else:
            s_arr = None
            s_ptr = ctypes.POINTER(ctypes.c_float)()
            s_len = 0
        if lane_mult_overrides:
            ov_arr = (ctypes.c_float * len(lane_mult_overrides))(*(float(v) for v in lane_mult_overrides))
            ov_ptr = ctypes.cast(ov_arr, ctypes.POINTER(ctypes.c_float))
            ov_len = len(lane_mult_overrides)
        else:
            ov_arr = None
            ov_ptr = ctypes.POINTER(ctypes.c_float)()
            ov_len = 0
        out_mask = ctypes.c_uint64(0)
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_set_explicit_hook_strengths")
        rc = fn(
            self._handle,
            s_ptr,
            s_len,
            int(b_lanes),
            ov_ptr,
            ov_len,
            ctypes.byref(out_mask),
        )
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_set_explicit_hook_strengths")
        return int(out_mask.value)

    def set_window_plan(self, plan: dict[str, Any]) -> None:
        if not self._supports_window_plan:
            raise RuntimeError(f"{type(self).__name__} uses window_meta per forward call")
        if not plan:
            self.clear_window_plan()
            return
        if getattr(self, "_handle", None) is None:
            self._pending_window_plan = dict(plan)
            return
        js_b = json.dumps(plan).encode("utf-8")
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_set_window_plan")
        rc = fn(self._handle, js_b)
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_set_window_plan")

    def clear_window_plan(self) -> None:
        self._pending_window_plan = None
        if self._supports_window_plan and getattr(self, "_handle", None) is not None:
            getattr(self._lib, f"dk_{self._ffi_prefix}_clear_window_plan")(self._handle)

    @property
    def mapped_vmm_bytes(self) -> int:
        if getattr(self, "_handle", None) is None:
            return 0
        return int(getattr(self._lib, f"dk_{self._ffi_prefix}_mapped_vmm_bytes")(self._handle))

    @property
    def is_parked(self) -> bool:
        if getattr(self, "_handle", None) is None:
            return False
        return bool(getattr(self._lib, f"dk_{self._ffi_prefix}_is_parked")(self._handle) != 0)

    def park_to_host(self) -> int:
        if getattr(self, "_handle", None) is None:
            return 0
        freed = ctypes.c_size_t(0)
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_park_to_host")
        rc = fn(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        if getattr(self, "_handle", None) is None:
            return 0
        mapped = ctypes.c_size_t(0)
        fn = getattr(self._lib, f"dk_{self._ffi_prefix}_resume_on_gpu")
        rc = fn(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, f"dk_{self._ffi_prefix}_resume_on_gpu")
        return int(mapped.value)


def _f32_input(view: memoryview) -> Any:
    if view.format != "f" or not view.c_contiguous:
        raise ValueError("Expected contiguous native float32 input")
    rows = ctypes.c_float * (view.nbytes // 4)
    if view.readonly:
        return rows.from_buffer_copy(view)
    values = rows.from_buffer(view)
    if ctypes.addressof(values) % ctypes.alignment(ctypes.c_float):
        raise ValueError("Expected aligned float32 input")
    return values


def _text_rows(data: Any, width: int) -> tuple[Any, int]:
    view = memoryview(data)
    if view.ndim != 2 or not view.shape[0] or view.shape[1] != width:
        raise ValueError(f"Expected nonempty [tokens, {width}] text features, got {view.shape}")
    return _f32_input(view), view.shape[0]


def _bf16_rows(data: Any, width: int) -> tuple[Any, int]:
    view = memoryview(data)
    if (view.ndim != 2 or not view.shape[0] or view.shape[1] != width
            or view.format != "H" or not view.c_contiguous):
        raise ValueError(f"Expected contiguous BF16 bits [tokens, {width}]")
    raw = ctypes.c_uint8 * view.nbytes
    return (raw.from_buffer_copy(view) if view.readonly else raw.from_buffer(view)), view.shape[0]


def _velocity_buffers(video: memoryview, audio: memoryview | None):
    out_v = memoryview(bytearray(video.nbytes)).cast("f", video.shape)
    out_a = memoryview(bytearray(audio.nbytes)).cast("f", audio.shape) if audio is not None else None
    return out_v, out_a


class DinksterH3Engine(_DinksterUnifiedEngineMixin):
    """Persistent MiniMax H3 engine wrapping `MiniMaxH3Engine` over C-ABI."""

    _ffi_prefix = "h3"
    _supports_window_plan = False

    def __init__(
        self,
        backend: DinksterBackend,
        checkpoint_path: str | Path,
        lora_path: str | Path | None = None,
        lora_strength: float = 1.0,
        init_cap_s_len: int = 6656,
        init_max_embed_rows: int = 7680,
        init_max_t_slots: int = 4,
        attn_meta: dict[str, Any] | None = None,
        prehoist_ts: list[float] | None = None,
        extra_vmm_headroom_bytes: int = 0,
    ) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._lora_b = str(lora_path).encode("utf-8") if lora_path else None
        self._lora_strength = float(lora_strength)
        self._refiner_lora_state: tuple[Any, bytes] | None = None
        self._init_cap_s_len = int(init_cap_s_len)
        self._init_max_embed_rows = int(init_max_embed_rows)
        self._init_max_t_slots = int(init_max_t_slots)
        self._attn_meta = dict(attn_meta or {})
        self._prehoist_ts = list(prehoist_ts) if prehoist_ts else None
        self._queued_sigmas: set[float] = set()
        self._extra_vmm_headroom_bytes = int(extra_vmm_headroom_bytes)
        self._handle = None
        self._refined_text_cache: dict[Any, Any] = {}
        self._init_unified_state()

    def _ensure_loaded(
        self,
        req_s_len: int = 0,
        req_embed_rows: int = 0,
        req_t_slots: int = 0,
    ) -> None:
        if self._handle is not None:
            return
        attn_b = json.dumps(self._attn_meta).encode("utf-8")
        if self._prehoist_ts:
            arr_t = ctypes.c_float * len(self._prehoist_ts)
            ts_arr = arr_t(*self._prehoist_ts)
            ts_ptr = ctypes.cast(ts_arr, ctypes.POINTER(ctypes.c_float))
            ts_len = len(self._prehoist_ts)
        else:
            ts_ptr = ctypes.POINTER(ctypes.c_float)()
            ts_len = 0

        self._handle = self._lib.dk_h3_engine_create(
            self.backend._handle,
            self._ckpt_b,
            self._lora_b,
            self._lora_strength,
            max(self._init_cap_s_len, req_s_len),
            max(self._init_max_embed_rows, req_embed_rows),
            max(self._init_max_t_slots, req_t_slots),
            attn_b,
            ts_ptr,
            ts_len,
            self._extra_vmm_headroom_bytes,
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_h3_engine_create")
        self._apply_pending_unified_state()
        if self._queued_sigmas:
            queued, self._queued_sigmas = sorted(self._queued_sigmas), set()
            self.prehoist_sigmas(queued)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_h3_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def num_resident_blocks(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_h3_engine_num_resident(self._handle))

    def prehoist_sigmas(self, sigmas: list[float]) -> None:
        if not sigmas:
            return
        vals = sorted({round(float(v), 7) for v in sigmas})
        if self._handle is None:
            # `prehoist_ts` at creation are timesteps; sigmas wait for the engine, which
            # converts them.
            self._queued_sigmas.update(vals)
            return
        arr = (ctypes.c_float * len(vals))(*vals)
        rc = self._lib.dk_h3_prehoist_sigmas(
            self._handle,
            ctypes.cast(arr, ctypes.POINTER(ctypes.c_float)),
            len(vals),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_h3_prehoist_sigmas")

    def set_static_lora_merge(self, mode: str, hooks: list[dict[str, Any]]) -> int:
        if not hooks or mode in ("", "bypass", "none", "off"):
            self.clear_static_lora_merge()
            return 0
        if getattr(self, "_handle", None) is None:
            self._pending_static_lora_merge = (str(mode), list(hooks))
            return 0
        mode_b = str(mode).encode("utf-8")
        js_b = json.dumps(hooks).encode("utf-8")
        matched = ctypes.c_size_t(0)
        rc = self._lib.dk_h3_set_static_lora_merge(
            self._handle, mode_b, js_b, ctypes.byref(matched)
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_h3_set_static_lora_merge")
        self._last_matched_merge_sites = int(matched.value)
        return self._last_matched_merge_sites

    def clear_static_lora_merge(self) -> None:
        self._pending_static_lora_merge = None
        self._last_matched_merge_sites = 0
        if getattr(self, "_handle", None) is not None:
            rc = self._lib.dk_h3_clear_static_lora_merge(self._handle)
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_clear_static_lora_merge")

    def set_refiner_lora(
        self,
        refiner_entries: list[Any] | str | None,
    ) -> None:
        """Sets the low-rank pairs the text refiner applies (merged or beside its weights)."""
        if refiner_entries and self._lora_b:
            raise RuntimeError(
                "MiniMax H3 engine: a LoRA on the text refiner was given both when the engine was "
                "created and as a ComfyUI patch; the engine merges one of them"
            )
        if not refiner_entries:
            self._refiner_lora_state = None
            return
        if isinstance(refiner_entries, str):
            js_b = json.dumps([{"path": refiner_entries, "strength_model": 1.0, "force_bypass": True}]).encode("utf-8")
            self._refiner_lora_state = ((refiner_entries, 1.0, True), js_b)
            return
        specs: list[dict[str, Any]] = []
        sigs: list[Any] = []
        for item in refiner_entries:
            if len(item) == 3:
                src, sm, force_bypass = item
            else:
                src, sm = item
                force_bypass = True
            sp = dict(src.spec)
            sp["strength_model"] = float(sm)
            sp["force_bypass"] = bool(force_bypass)
            specs.append(sp)
            sigs.append((src.sig_key, float(sm), bool(force_bypass)))
        self._refiner_lora_state = (tuple(sigs), json.dumps(specs).encode("utf-8"))

    def refine_text(self, qwen_hidden_torch: Any) -> Any:
        import torch

        if qwen_hidden_torch.ndim == 3 and qwen_hidden_torch.shape[0] > 1:
            return torch.cat([self.refine_text(sample) for sample in qwen_hidden_torch])
        t_bf16 = qwen_hidden_torch.detach().to(device="cpu", dtype=torch.bfloat16)
        if t_bf16.ndim == 3 and t_bf16.shape[0] == 1:
            t_bf16 = t_bf16[0]
        digest = hashlib.sha256(t_bf16.contiguous().view(torch.uint8).numpy()).digest()
        ref_sig = self._refiner_lora_state[0] if self._refiner_lora_state is not None else None
        cache_key = (tuple(t_bf16.shape), digest, ref_sig, self._lora_b)
        if cache_key in self._refined_text_cache:
            return self._refined_text_cache[cache_key].to(device=qwen_hidden_torch.device, copy=True)

        refined = self.refine_text_buffer(t_bf16.float().contiguous().numpy())
        refined_cpu = torch.frombuffer(refined, dtype=torch.bfloat16).reshape(1, *refined.shape)
        if len(self._refined_text_cache) >= 16:
            self._refined_text_cache.pop(next(iter(self._refined_text_cache)))
        self._refined_text_cache[cache_key] = refined_cpu
        return refined_cpu.to(device=qwen_hidden_torch.device, copy=True)

    def refine_text_buffer(self, features: Any) -> memoryview:
        """Borrow contiguous f32 [tokens, 5120]; return owned BF16 bits [tokens, 5376]."""
        rows, text_len = _text_rows(features, 5120)
        output = bytearray(text_len * 5376 * 2)
        out = (ctypes.c_uint8 * len(output)).from_buffer(output)
        if self._refiner_lora_state is not None:
            _sig, hooks_js_b = self._refiner_lora_state
            rc = self._lib.dk_h3_refine_text_with_hooks(
                self.backend._handle,
                self._ckpt_b,
                hooks_js_b,
                rows, text_len, out,
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_refine_text_with_hooks")
        elif self._handle is None:
            rc = self._lib.dk_h3_refine_text_standalone(
                self.backend._handle,
                self._ckpt_b,
                self._lora_b,
                self._lora_strength,
                rows, text_len, out,
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_refine_text_standalone")
        else:
            rc = self._lib.dk_h3_refine_text(self._handle, rows, text_len, out)
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_refine_text")
        return memoryview(output).cast("H", (text_len, 5376))

    def _prepare_velocity(self, vid_t, orig_h, orig_w, aud_t, text_len, window_meta, references):
        eff_t = min(vid_t, int(window_meta["context_length"]) + 1) if window_meta else vid_t
        tokens = eff_t * ((orig_h + 1) // 2) * ((orig_w + 1) // 2) + aud_t + text_len
        capacity = ((tokens + 4096 + 127) // 128) * 128
        self._ensure_loaded(
            req_s_len=capacity,
            req_embed_rows=capacity,
            req_t_slots=max(8, 4 + 2 * references),
        )
        self._ensure_resumed_for_forward()

    def forward_velocity_buffer(
        self,
        video_x: Any,
        audio_x: Any | None,
        context_bf16: Any,
        sigma: float,
        *,
        token_tags: list[int] | None = None,
    ) -> tuple[memoryview, memoryview | None]:
        """One text-conditioned step. Return owned f32 velocities matching the input shapes.

        Borrow writable contiguous host buffers until return; copy read-only inputs.
        Context holds the native unsigned short BF16 bits from refine_text_buffer.
        """
        video = memoryview(video_x)
        if video.ndim != 5 or video.shape[:2] != (1, 24) or not video.nbytes:
            raise ValueError("Expected nonempty video [1, 24, T, H, W]")
        vx = _f32_input(video)
        vid_t, height, width = video.shape[2:]
        audio = memoryview(audio_x) if audio_x is not None else None
        if audio is not None and (audio.ndim != 4 or audio.shape[:3] != (1, 32, 2) or not audio.nbytes):
            raise ValueError("Expected nonempty audio [1, 32, 2, T]")
        ax = _f32_input(audio) if audio is not None else None
        aud_t = audio.shape[-1] if audio is not None else 0
        context, text_len = _bf16_rows(context_bf16, 5376)
        if token_tags is None:
            token_tags = [1] * text_len
        if len(token_tags) != text_len:
            raise ValueError("Expected one tag per text token")
        tags = (ctypes.c_int64 * text_len)(*token_tags)
        self._prepare_velocity(vid_t, height, width, aud_t, text_len, None, 0)
        out_v, out_a = _velocity_buffers(video, audio)
        rc = self._lib.dk_h3_forward_velocity(
            self._handle, context, len(context), tags, text_len, vx, ax,
            vid_t, height, width, aud_t, float(sigma), 0,
            b"{}", None, None, 0, json.dumps(self._attn_meta).encode(), None,
            _f32_input(out_v), _f32_input(out_a) if out_a is not None else None,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_h3_forward_velocity")
        return out_v, out_a

    def forward_velocity(
        self,
        video_x: Any,
        audio_x: Any | None,
        context_bf16: Any,
        sigma: float,
        step_idx: int,
        payload: dict[str, Any] | None,
        denoise_mask: Any | None,
        audio_denoise_mask: Any | None,
        attn_meta: dict[str, Any],
        window_meta: dict[str, Any] | None = None,
    ) -> list[Any]:
        import torch

        payload = payload or {}
        dev = video_x.device
        vid_dtype = video_x.dtype
        aud_dtype = audio_x.dtype if audio_x is not None else vid_dtype

        ctx_cpu = context_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if ctx_cpu.ndim == 3:
            ctx_cpu = ctx_cpu[0]
        if ctx_cpu.ndim != 2 or not ctx_cpu.shape[0] or ctx_cpu.shape[1] != 5376:
            raise ValueError("Expected refined text [tokens, 5376]")
        text_len = int(ctx_cpu.shape[0])
        ctx_u8 = ctx_cpu.view(torch.uint8).reshape(-1)

        tags_t = payload.get("text_token_tags")
        if tags_t is not None:
            tags_cpu = tags_t.detach().to(device="cpu", dtype=torch.int64).reshape(-1).contiguous()
            if tags_cpu.numel() != text_len:
                raise ValueError("Expected one tag per text token")
        else:
            tags_cpu = torch.ones((text_len,), dtype=torch.int64, device="cpu")

        _, _, vid_t, orig_h, orig_w = video_x.shape
        has_audio = audio_x is not None and audio_x.numel() > 0
        aud_t = int(audio_x.shape[-1]) if has_audio else 0

        # Gather conditioning tensor buffers without copying into JSON
        held_tensors: list[Any] = []
        buf_ptrs_py: list[Any] = []
        buf_lens_py: list[int] = []

        def _push_f32(t: Any) -> int:
            tc = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            held_tensors.append(tc)
            idx = len(buf_ptrs_py)
            buf_ptrs_py.append(ctypes.cast(tc.data_ptr(), ctypes.POINTER(ctypes.c_float)))
            buf_lens_py.append(int(tc.numel()))
            return idx

        kf_descs = []
        for kf in payload.get("keyframes") or []:
            vlat = kf.get("latent")
            alat = kf.get("audio_latent")
            vb = _push_f32(vlat) if vlat is not None else -1
            ab = _push_f32(alat) if alat is not None else -1
            kf_descs.append(
                {
                    "resolved_frame_index": float(kf["resolved_frame_index"]),
                    "video_buf": vb,
                    "vt": int(vlat.shape[2]) if vlat is not None else 0,
                    "lat_h": int(vlat.shape[3]) if vlat is not None else 0,
                    "lat_w": int(vlat.shape[4]) if vlat is not None else 0,
                    "audio_buf": ab,
                    "rt": int(alat.shape[-1]) if alat is not None else 0,
                }
            )

        ref_descs = []
        for blk in payload.get("refs") or []:
            vlat = blk.get("latent")
            alat = blk.get("audio_latent")
            vb = _push_f32(vlat) if vlat is not None else -1
            ab = _push_f32(alat) if alat is not None else -1
            ref_descs.append(
                {
                    "kind": str(blk["kind"]),
                    "video_buf": vb,
                    "latent_t": int(blk.get("latent_t", vlat.shape[2] if vlat is not None else 1)),
                    "latent_h": int(blk.get("latent_h", vlat.shape[3] if vlat is not None else 0)),
                    "latent_w": int(blk.get("latent_w", vlat.shape[4] if vlat is not None else 0)),
                    "audio_buf": ab,
                    "ref_audio_t": int(blk.get("ref_audio_t", alat.shape[-1] if alat is not None else 0)),
                }
            )

        dm_buf = -1
        dm_h = 0
        dm_w = 0
        if denoise_mask is not None:
            dm_s = denoise_mask[0, 0] if denoise_mask.ndim == 5 else denoise_mask
            dm_h = int(dm_s.shape[-2])
            dm_w = int(dm_s.shape[-1])
            dm_buf = _push_f32(dm_s)

        adm_buf = -1
        if audio_denoise_mask is not None:
            adm_s = audio_denoise_mask[0, 0] if audio_denoise_mask.ndim >= 3 else audio_denoise_mask
            adm_buf = _push_f32(adm_s.reshape(-1))

        cond_meta = {
            "visual_cond_noise_aug": float(payload.get("visual_cond_noise_aug", 0.999)),
            "audio_cond_noise_aug": float(payload.get("audio_cond_noise_aug", 1.0)),
            "seed": int(payload.get("seed", 0)),
            "keyframes": kf_descs,
            "refs": ref_descs,
            "denoise_mask_buf": dm_buf,
            "denoise_mask_h": dm_h,
            "denoise_mask_w": dm_w,
            "audio_denoise_mask_buf": adm_buf,
        }

        num_bufs = len(buf_ptrs_py)
        if num_bufs > 0:
            ptr_arr = (ctypes.POINTER(ctypes.c_float) * num_bufs)(*buf_ptrs_py)
            len_arr = (ctypes.c_size_t * num_bufs)(*buf_lens_py)
            c_ptrs = ctypes.cast(ptr_arr, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)))
            c_lens = ctypes.cast(len_arr, ctypes.POINTER(ctypes.c_size_t))
        else:
            c_ptrs = ctypes.POINTER(ctypes.POINTER(ctypes.c_float))()
            c_lens = ctypes.POINTER(ctypes.c_size_t)()

        cond_b = json.dumps(cond_meta).encode("utf-8")
        attn_b = json.dumps(attn_meta).encode("utf-8")
        win_b = json.dumps(window_meta).encode("utf-8") if window_meta else None

        self._prepare_velocity(
            int(vid_t), int(orig_h), int(orig_w), aud_t, text_len, window_meta, len(kf_descs) + len(ref_descs)
        )

        dt_code = _torch_dtype_code(vid_dtype)
        if video_x.is_cuda and window_meta is None and dt_code >= 0:
            vx_dev = video_x.detach().contiguous()
            out_v_dev = torch.empty_like(vx_dev)
            if has_audio:
                ax_dev = audio_x.detach().to(device=dev, dtype=vid_dtype).contiguous()
                out_a_dev = torch.empty_like(ax_dev)
                ax_dev_ptr = ctypes.c_void_p(ax_dev.data_ptr())
                out_a_dev_ptr = ctypes.c_void_p(out_a_dev.data_ptr())
            else:
                out_a_dev = None
                ax_dev_ptr = ctypes.c_void_p(0)
                out_a_dev_ptr = ctypes.c_void_p(0)
            stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

            rc = self._lib.dk_h3_forward_velocity_device(
                self._handle,
                ctypes.cast(ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                int(ctx_u8.numel()),
                ctypes.cast(tags_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                text_len,
                ctypes.c_void_p(vx_dev.data_ptr()),
                ax_dev_ptr,
                int(dt_code),
                int(vid_t),
                int(orig_h),
                int(orig_w),
                int(aud_t),
                float(sigma),
                cond_b,
                c_ptrs,
                c_lens,
                num_bufs,
                attn_b,
                ctypes.c_void_p(out_v_dev.data_ptr()),
                out_a_dev_ptr,
                int(dt_code),
                stream_ptr,
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_forward_velocity_device")
            if out_a_dev is not None:
                return [out_v_dev, out_a_dev.to(dtype=aud_dtype) if aud_dtype != vid_dtype else out_a_dev]
            return [out_v_dev]

        vx_cpu = video_x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if has_audio:
            ax_cpu = audio_x.detach().to(device="cpu", dtype=torch.float32).contiguous()
            ax_ptr = ctypes.cast(ax_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
        else:
            ax_cpu = None
            ax_ptr = ctypes.POINTER(ctypes.c_float)()

        out_v = torch.empty_like(vx_cpu)
        out_a = torch.empty_like(ax_cpu) if ax_cpu is not None else None
        out_a_ptr = (
            ctypes.cast(out_a.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if out_a is not None
            else ctypes.POINTER(ctypes.c_float)()
        )

        rc = self._lib.dk_h3_forward_velocity(
            self._handle,
            ctypes.cast(ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            int(ctx_u8.numel()),
            ctypes.cast(tags_cpu.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            text_len,
            ctypes.cast(vx_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ax_ptr,
            int(vid_t),
            int(orig_h),
            int(orig_w),
            int(aud_t),
            float(sigma),
            int(step_idx),
            cond_b,
            c_ptrs,
            c_lens,
            num_bufs,
            attn_b,
            win_b,
            ctypes.cast(out_v.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out_a_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_h3_forward_velocity")

        res_v = out_v.to(device=dev, dtype=vid_dtype)
        if out_a is not None:
            res_a = out_a.to(device=dev, dtype=aud_dtype)
            return [res_v, res_a]
        return [res_v]


class DinksterLtx2Engine:
    """Persistent LTX-2.5 22B AV engine wrapping `Ltx2AvEngine` over C-ABI."""

    def __init__(
        self,
        backend: DinksterBackend,
        checkpoint_path: str | Path,
        init_v_tok: int = 4320,
        init_a_tok: int = 128,
        init_ctx_tok: int = 1024,
        attn_meta: dict[str, Any] | None = None,
    ) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._init_v_tok = int(init_v_tok)
        self._init_a_tok = int(init_a_tok)
        self._init_ctx_tok = int(init_ctx_tok)
        self._attn_meta = dict(attn_meta or {})
        self._handle = None
        self._preproc_text_cache: dict[Any, Any] = {}
        self._pending_sigmas: list[float] | None = None

    def prehoist_sigmas(self, sigmas: list[float]) -> None:
        self._pending_sigmas = [float(s) for s in sigmas if float(s) > 0.0]
        if self._handle is not None and self._pending_sigmas:
            arr_t = ctypes.c_float * len(self._pending_sigmas)
            s_arr = arr_t(*self._pending_sigmas)
            if self._lib.dk_ltx2_prehoist_sigmas(
                self._handle,
                ctypes.cast(s_arr, ctypes.POINTER(ctypes.c_float)),
                len(self._pending_sigmas),
            ):
                _raise_last_err(self._lib, "dk_ltx2_prehoist_sigmas")
            self._pending_sigmas = None

    def _ensure_loaded(self, req_v_tok: int = 0, req_a_tok: int = 0, req_ctx_tok: int = 0) -> None:
        if self._handle is not None:
            if self._pending_sigmas:
                self.prehoist_sigmas(self._pending_sigmas)
            return
        attn_b = json.dumps(self._attn_meta).encode("utf-8")
        self._handle = self._lib.dk_ltx2_engine_create(
            self.backend._handle,
            self._ckpt_b,
            max(self._init_v_tok, req_v_tok),
            max(self._init_a_tok, req_a_tok),
            max(self._init_ctx_tok, req_ctx_tok),
            attn_b,
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_ltx2_engine_create")
        if self._pending_sigmas:
            self.prehoist_sigmas(self._pending_sigmas)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_ltx2_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def num_resident_blocks(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_ltx2_engine_num_resident(self._handle))

    def preprocess_text(self, context_torch: Any) -> Any:
        import torch

        if context_torch.ndim == 3 and context_torch.shape[0] > 1:
            return torch.cat([self.preprocess_text(sample) for sample in context_torch])
        c_cpu = context_torch.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if c_cpu.ndim == 3 and c_cpu.shape[0] == 1:
            c_cpu = c_cpu[0]
        cache_key = (tuple(c_cpu.shape), hashlib.sha256(c_cpu.numpy()).digest())
        if cache_key in self._preproc_text_cache:
            return self._preproc_text_cache[cache_key].to(device=context_torch.device, copy=True)

        video, audio = self.preprocess_text_buffer(c_cpu.numpy())
        v_bf16 = torch.frombuffer(video, dtype=torch.bfloat16).reshape(1, *video.shape)
        a_bf16 = torch.frombuffer(audio, dtype=torch.bfloat16).reshape(1, *audio.shape)
        cat_cpu = torch.cat((v_bf16, a_bf16), dim=-1)
        if len(self._preproc_text_cache) >= 16:
            self._preproc_text_cache.pop(next(iter(self._preproc_text_cache)))
        self._preproc_text_cache[cache_key] = cat_cpu
        return cat_cpu.to(device=context_torch.device, copy=True)

    def preprocess_text_buffer(self, features: Any) -> tuple[memoryview, memoryview]:
        """Borrow f32 [tokens, 6144]; return owned BF16 video and audio rows, padded by the connector."""
        rows, t_in = _text_rows(features, 6144)
        s_conn = (max(1024, t_in) + 127) // 128 * 128
        video = bytearray(s_conn * 4096 * 2)
        audio = bytearray(s_conn * 2048 * 2)
        out_v = (ctypes.c_uint8 * len(video)).from_buffer(video)
        out_a = (ctypes.c_uint8 * len(audio)).from_buffer(audio)
        s_out = ctypes.c_size_t(0)
        if self._handle is None:
            rc = self._lib.dk_ltx2_preprocess_text_standalone(
                self.backend._handle,
                self._ckpt_b,
                rows, t_in, out_v, out_a,
                ctypes.byref(s_out),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_ltx2_preprocess_text_standalone")
        else:
            rc = self._lib.dk_ltx2_preprocess_text(
                self._handle,
                rows, t_in, out_v, out_a,
                ctypes.byref(s_out),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_ltx2_preprocess_text")
        if s_out.value != s_conn:
            raise RuntimeError(f"Expected {s_conn} connector rows, got {s_out.value}")
        return memoryview(video).cast("H", (s_conn, 4096)), memoryview(audio).cast("H", (s_conn, 2048))

    def forward_velocity_buffer(
        self,
        video_x: Any,
        audio_x: Any | None,
        context_bf16: tuple[memoryview, memoryview],
        v_sigma: float,
        a_sigma: float,
        frame_rate: float,
    ) -> tuple[memoryview, memoryview | None]:
        """Use the two preprocess_text_buffer outputs directly, returning owned f32 velocities.

        Borrow writable contiguous host buffers until return; copy read-only inputs.
        """
        video = memoryview(video_x)
        if video.ndim != 5 or video.shape[:2] != (1, 128) or not video.nbytes:
            raise ValueError("Expected nonempty video [1, 128, T, H, W]")
        vx = _f32_input(video)
        frames, height, width = video.shape[2:]
        audio = memoryview(audio_x) if audio_x is not None else None
        if audio is not None and (
            audio.ndim != 4 or audio.shape[:2] != (1, 8) or audio.shape[-1] != 16 or not audio.nbytes
        ):
            raise ValueError("Expected nonempty audio [1, 8, T, 16]")
        ax = _f32_input(audio) if audio is not None else None
        aud_t = audio.shape[2] if audio is not None else 0
        video_ctx, audio_ctx = context_bf16
        vc, tokens = _bf16_rows(video_ctx, 4096)
        ac, audio_tokens = _bf16_rows(audio_ctx, 2048)
        if tokens != audio_tokens:
            raise ValueError("Video and audio context lengths must match")
        if self.is_parked:
            self.resume_on_gpu()
        self._ensure_loaded(frames * height * width, aud_t, tokens)
        out_v, out_a = _velocity_buffers(video, audio)
        rc = self._lib.dk_ltx2_forward_velocity(
            self._handle, vc, ac, tokens, vx, ax, frames, height, width, aud_t,
            float(v_sigma), float(a_sigma), float(frame_rate), json.dumps(self._attn_meta).encode(),
            _f32_input(out_v), _f32_input(out_a) if out_a is not None else None,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_ltx2_forward_velocity")
        return out_v, out_a

    @property
    def mapped_vmm_bytes(self) -> int:
        return int(self._lib.dk_ltx2_mapped_vmm_bytes(self._handle))

    @property
    def is_parked(self) -> bool:
        return bool(self._lib.dk_ltx2_is_parked(self._handle) != 0)

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        if self._lib.dk_ltx2_park_to_host(self._handle, ctypes.byref(freed)) != 0:
            _raise_last_err(self._lib, "dk_ltx2_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 256 << 20) -> int:
        mapped = ctypes.c_size_t(0)
        if self._lib.dk_ltx2_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped)) != 0:
            _raise_last_err(self._lib, "dk_ltx2_resume_on_gpu")
        return int(mapped.value)

    def _context_bytes(self, context_bf16: Any) -> tuple[Any, Any, int]:
        """The video and audio halves of one sample's text context as host bytes."""
        import torch

        ctx_cpu = context_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if ctx_cpu.ndim == 3:
            ctx_cpu = ctx_cpu[0]
        ctx_tok = int(ctx_cpu.shape[0])
        v_ctx_u8 = ctx_cpu[:, :4096].contiguous().view(torch.uint8).reshape(-1)
        a_ctx_u8 = ctx_cpu[:, 4096:6144].contiguous().view(torch.uint8).reshape(-1)
        return v_ctx_u8, a_ctx_u8, ctx_tok

    def forward_velocity_lanes(
        self,
        video_x: Any,
        audio_x: Any | None,
        context_bf16: Any,
        v_sigma: float,
        a_sigma: float,
        frame_rate: float,
        attn_meta: dict[str, Any],
    ) -> Any | None:
        """One evaluation of a batch whose samples share sigmas, with every sample going through
        each block before the next block runs, so streamed weights cross to the device once.
        Returns None when the batch cannot take this path and the caller runs it per sample."""
        import torch

        batch = int(video_x.shape[0])
        dt_code = _torch_dtype_code(video_x.dtype)
        if not video_x.is_cuda or dt_code < 0 or int(context_bf16.shape[0]) != batch:
            return None
        ctxs = [self._context_bytes(context_bf16[i : i + 1]) for i in range(batch)]
        ctx_tok = ctxs[0][2]
        if any(c[2] != ctx_tok for c in ctxs):
            return None
        if self.is_parked:
            self.resume_on_gpu()

        _, _, vid_f, vid_h, vid_w = video_x.shape
        has_audio = audio_x is not None and audio_x.numel() > 0
        aud_t = int(audio_x.shape[2]) if has_audio else 0
        self._ensure_loaded(req_v_tok=int(vid_f * vid_h * vid_w), req_a_tok=aud_t, req_ctx_tok=int(ctx_tok))

        vx_dev = video_x.detach().contiguous()
        out_v = torch.empty_like(vx_dev)
        ax_dev = audio_x.detach().to(device=video_x.device, dtype=video_x.dtype).contiguous() if has_audio else None
        out_a = torch.empty_like(ax_dev) if has_audio else None

        ptrs = ctypes.c_void_p * batch
        rc = self._lib.dk_ltx2_forward_velocity_device_lanes(
            self._handle,
            batch,
            ptrs(*[c[0].data_ptr() for c in ctxs]),
            ptrs(*[c[1].data_ptr() for c in ctxs]),
            int(ctx_tok),
            ptrs(*[vx_dev[i].data_ptr() for i in range(batch)]),
            ptrs(*[ax_dev[i].data_ptr() if has_audio else None for i in range(batch)]),
            int(dt_code),
            int(vid_f),
            int(vid_h),
            int(vid_w),
            aud_t,
            float(v_sigma),
            float(a_sigma),
            float(frame_rate),
            json.dumps(attn_meta).encode("utf-8"),
            ptrs(*[out_v[i].data_ptr() for i in range(batch)]),
            ptrs(*[out_a[i].data_ptr() if has_audio else None for i in range(batch)]),
            int(dt_code),
            ctypes.c_void_p(torch.cuda.current_stream(video_x.device).cuda_stream),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_ltx2_forward_velocity_device_lanes")
        if out_a is None:
            return out_v
        return [out_v, out_a.to(dtype=audio_x.dtype) if audio_x.dtype != video_x.dtype else out_a]

    def forward_velocity(
        self,
        video_x: Any,
        audio_x: Any | None,
        context_bf16: Any,
        v_sigma: float,
        a_sigma: float,
        frame_rate: float,
        attn_meta: dict[str, Any],
    ) -> Any:
        import torch

        if self.is_parked:
            self.resume_on_gpu()

        dev = video_x.device
        vid_dtype = video_x.dtype
        aud_dtype = audio_x.dtype if audio_x is not None else vid_dtype

        v_ctx_u8, a_ctx_u8, ctx_tok = self._context_bytes(context_bf16)

        _, _, vid_f, vid_h, vid_w = video_x.shape
        has_audio = audio_x is not None and audio_x.numel() > 0
        aud_t = int(audio_x.shape[2]) if has_audio else 0

        attn_b = json.dumps(attn_meta).encode("utf-8")
        self._ensure_loaded(
            req_v_tok=int(vid_f * vid_h * vid_w),
            req_a_tok=int(aud_t),
            req_ctx_tok=int(ctx_tok),
        )

        # Zero-Copy GPU Device-Pointer fast path!
        dt_code = _torch_dtype_code(vid_dtype)
        if video_x.is_cuda and dt_code >= 0:
            vx_dev = video_x.detach().contiguous()
            out_v_dev = torch.empty_like(vx_dev)
            if has_audio:
                ax_dev = audio_x.detach().to(device=dev, dtype=vid_dtype).contiguous()
                out_a_dev = torch.empty_like(ax_dev)
                ax_dev_ptr = ctypes.c_void_p(ax_dev.data_ptr())
                out_a_dev_ptr = ctypes.c_void_p(out_a_dev.data_ptr())
            else:
                out_a_dev = None
                ax_dev_ptr = ctypes.c_void_p(0)
                out_a_dev_ptr = ctypes.c_void_p(0)
            stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

            rc = self._lib.dk_ltx2_forward_velocity_device(
                self._handle,
                ctypes.cast(v_ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(a_ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctx_tok,
                ctypes.c_void_p(vx_dev.data_ptr()),
                ax_dev_ptr,
                int(dt_code),
                int(vid_f),
                int(vid_h),
                int(vid_w),
                int(aud_t),
                float(v_sigma),
                float(a_sigma),
                float(frame_rate),
                attn_b,
                ctypes.c_void_p(out_v_dev.data_ptr()),
                out_a_dev_ptr,
                int(dt_code),
                stream_ptr,
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_ltx2_forward_velocity_device")
            if out_a_dev is not None:
                return [out_v_dev, out_a_dev.to(dtype=aud_dtype) if aud_dtype != vid_dtype else out_a_dev]
            return out_v_dev

        vx_cpu = video_x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if has_audio:
            ax_cpu = audio_x.detach().to(device="cpu", dtype=torch.float32).contiguous()
            ax_ptr = ctypes.cast(ax_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
        else:
            ax_cpu = None
            ax_ptr = ctypes.POINTER(ctypes.c_float)()

        out_v = torch.empty_like(vx_cpu)
        out_a = torch.empty_like(ax_cpu) if ax_cpu is not None else None
        out_a_ptr = (
            ctypes.cast(out_a.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if out_a is not None
            else ctypes.POINTER(ctypes.c_float)()
        )

        rc = self._lib.dk_ltx2_forward_velocity(
            self._handle,
            ctypes.cast(v_ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(a_ctx_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            ctx_tok,
            ctypes.cast(vx_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ax_ptr,
            int(vid_f),
            int(vid_h),
            int(vid_w),
            int(aud_t),
            float(v_sigma),
            float(a_sigma),
            float(frame_rate),
            attn_b,
            ctypes.cast(out_v.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out_a_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_ltx2_forward_velocity")

        res_v = out_v.to(device=dev, dtype=vid_dtype)
        if out_a is not None:
            return [res_v, out_a.to(device=dev, dtype=aud_dtype)]
        return res_v


class DinksterLlmEngine:
    """Decode on one backend or an ordered tuple of assigned GPUs with mode 'tp' or 'pp'.

    An engine loaded with `grant=` belongs to managed execution: the grant has to have
    declared the checkpoint as `qwen3_llm.generation`, and each generation runs under the
    `grant=` that call passes. Its devices are the grant's, and `mode` is the method
    `text_encoder_ranks` chose for those weights: `single` for the whole model on one
    device, `pp` for a pipeline with a stage on each device, in their order and of any
    kind, or `tp` for a tensor parallel rank on each GPU, which the grant has to have
    declared with `tp_ranks` of that many. A load the runtime cannot make as asked
    raises, and nothing stands in for it."""

    @staticmethod
    def estimate_generation(
        checkpoint_path: str | Path,
        max_seq_len: int = 2048,
        max_prefill_len: int = 1024,
        *,
        devices: tuple[str, ...],
        mode: str | None = None,
        granularities: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        """Plan full residency for ('cpu',) or ordered CUDA IDs without creating a backend.

        Host bytes include CPU scratch and possible host communication buffers.
        CUDA ranks report model pool capacity separately from driver startup costs.
        """
        cpu = devices == ("cpu",)
        if not devices or len(set(devices)) != len(devices) or not cpu and any(
            not d.startswith("cuda:") or not d[5:].isdigit() or str(int(d[5:])) != d[5:] for d in devices
        ):
            raise ValueError("Expected one CPU or distinct CUDA device IDs")
        if granularities is None:
            granularities = (4096 if cpu else 2 << 20,) * len(devices)
        if len(granularities) != len(devices) or any(not 0 < g <= 1 << 30 for g in granularities):
            raise ValueError("Expected one mapping granularity per device")
        if not 0 < max_seq_len < 2**31 or not 0 < max_prefill_len < 2**31:
            raise ValueError("Expected positive int32 generation limits")
        lib = _get_ffi()
        out = ctypes.create_string_buffer(4096)
        if lib.dk_llm_estimate_generation(
            str(checkpoint_path).encode(), max_seq_len, max_prefill_len,
            mode.encode() if mode is not None else None, cpu,
            (ctypes.c_size_t * len(devices))(*granularities), len(devices), out, len(out),
        ) != 0:
            _raise_last_err(lib, "dk_llm_estimate_generation")
        result = json.loads(out.value)
        result["devices"] = dict(zip(devices, result["devices"], strict=True))
        return result

    def __init__(
        self,
        backend: DinksterBackend | tuple[DinksterBackend, ...],
        checkpoint_path: str | Path,
        max_seq_len: int = 2048,
        max_prefill_len: int = 1024,
        rope_theta_override: float = 0.0,
        *,
        mode: str | None = None,
        grant: ManagedGrant | None = None,
    ) -> None:
        # Encoders with different tokenizers can share this decoder's KV cache and scratch.
        self._lock = Lock()
        self._lib = _get_ffi()
        self.backends = (backend,) if isinstance(backend, DinksterBackend) else tuple(backend)
        handles = (ctypes.c_void_p * len(self.backends))(*(be._handle for be in self.backends))
        if grant is None:
            # The whole model on one backend is loaded with no mode.
            split = mode.encode("utf-8") if mode not in (None, "single") else None
        else:
            split = (mode or "single").encode("utf-8")
        self._handle = _load(
            self._lib, "llm_engine", grant, handles, len(handles), split,
            str(checkpoint_path).encode("utf-8"), int(max_seq_len), int(max_prefill_len),
            float(rope_theta_override), suffix="_on_backends",
        )
        # What the model runs as: its `method`, its `parts` in the order of `backends`
        # with the `device`, `backend` kind, `layers` and `rank` of each, the `handoff`
        # between them and the `activations` a generation keeps.
        self.dispatch: dict[str, Any] = json.loads(self._lib.dk_llm_engine_dispatch(self._handle))
        self._weight_owners = self._lib.dk_llm_engine_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    @property
    def backend(self) -> DinksterBackend:
        if len(self.backends) != 1:
            raise ValueError("Track every backend in engine.backends for parallel generation")
        return self.backends[0]

    @property
    def resident_ram_bytes(self) -> int:
        with self._lock:
            return self._lib.dk_llm_engine_resident_ram_bytes(self._handle)

    def mapped_bytes_by_rank(self) -> list[int]:
        """Device bytes each part of the model holds now, in the order of `backends`."""
        sizes = (ctypes.c_size_t * len(self.backends))()
        with self._lock:
            if self._handle:
                self._lib.dk_llm_engine_mapped_bytes_by_device(self._handle, sizes, len(sizes))
        return list(sizes)

    def park_to_host(self) -> int:
        """Take the model's weights off its devices and let go of its KV caches and
        workspaces. Returns the device bytes freed. The next generation brings the
        weights back."""
        freed = ctypes.c_size_t(0)
        with self._lock:
            rc = self._lib.dk_llm_engine_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_llm_engine_park_to_host")
        return int(freed.value)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_handle", None):
                self._lib.dk_llm_engine_destroy(self._handle)
                self._handle = None

    def __del__(self) -> None:
        self.close()

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        seed: int = 42,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        grant: ManagedGrant | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        p_len = len(prompt_ids)
        p_arr = (ctypes.c_int32 * p_len)(*(int(x) for x in prompt_ids))
        out_arr = (ctypes.c_int32 * max_new_tokens)()
        m_arr = (ctypes.c_double * 8)()
        with self._lock:
            _bind(self._lib, "llm_engine", grant, self._handle)
            rc = self._lib.dk_llm_generate_with_penalties(
                self._handle,
                ctypes.cast(p_arr, ctypes.POINTER(ctypes.c_int32)),
                p_len,
                int(max_new_tokens),
                1 if do_sample else 0,
                float(temperature),
                int(top_k),
                float(top_p),
                int(seed),
                ctypes.cast(out_arr, ctypes.POINTER(ctypes.c_int32)),
                ctypes.cast(m_arr, ctypes.POINTER(ctypes.c_double)),
                float(min_p),
                float(repetition_penalty),
                float(presence_penalty),
            )
        if rc != 0:
            _raise_last_err(self._lib, "dk_llm_generate_with_penalties")
        metrics = {
            "load_s": float(m_arr[0]),
            "prefill_ms": float(m_arr[1]),
            "decode_ms": float(m_arr[2]),
            "prefill_tok_per_s": float(m_arr[3]),
            "decode_tok_per_s": float(m_arr[4]),
            "decode_ms_per_tok": float(m_arr[5]),
            "effective_gb_per_s": float(m_arr[6]),
            "whole_model_cuda_graph": bool(m_arr[7] > 0.5),
        }
        return [int(out_arr[i]) for i in range(max_new_tokens)], metrics


_GLOBAL_RUN_SEQ: int = 1


def _next_run_seq() -> int:
    global _GLOBAL_RUN_SEQ
    _GLOBAL_RUN_SEQ += 1
    return _GLOBAL_RUN_SEQ


def _make_ctx_fp(run_seq: int, cond_tag: tuple[int, ...], b_ctx: int, l_ctx: int) -> int:
    if run_seq <= 0:
        return 0
    h = (run_seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    for v in cond_tag:
        h = ((h ^ (int(v) + 0x100)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h = ((h ^ ((b_ctx << 20) | l_ctx)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return h if h != 0 else 1


class DinksterUnetEngine(_DinksterUnifiedEngineMixin):
    """Unified Convolutional UNet Engine (`SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`)
    with native `AnimateDiff-Evolved` motion modules and Whole-UNet CUDA Graph capture."""

    _ffi_prefix = "unet"
    _supports_window_plan = True

    def __init__(
        self,
        backend: DinksterBackend,
        checkpoint_path: str | Path,
        *,
        animatediff_path: str | Path | None = None,
        animatediff_config: dict[str, Any] | None = None,
    ) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._pending_ad: tuple[str, dict[str, Any]] | None = (
            (str(animatediff_path), dict(animatediff_config or {}))
            if animatediff_path is not None
            else None
        )
        self._handle = None
        self._init_unified_state()

    def _ensure_loaded(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._lib.dk_unet_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_unet_engine_create")
        if self._pending_ad is not None:
            mm_path, cfg = self._pending_ad
            self._pending_ad = None
            self.attach_animatediff(mm_path, **cfg)
        self._apply_pending_unified_state()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_unet_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset_step_state(self) -> None:
        if self._handle is not None:
            self._lib.dk_unet_reset_step_state(self._handle)

    def detach_animatediff(self) -> None:
        self._pending_ad = None
        if self._handle is not None:
            self._lib.dk_unet_detach_animatediff(self._handle)

    def attach_animatediff(
        self,
        mm_path: str | Path,
        *,
        video_frames: int = 16,
        effect_multival: float = 1.0,
        scale_multival: float = 1.0,
        context_length: int = 0,
        context_stride: int = 1,
        context_overlap: int = 4,
        schedule: str = "uniform_standard",
        fuse_method: str = "pyramid",
        closed_loop: bool = False,
    ) -> None:
        self._ensure_loaded()
        rc = self._lib.dk_unet_attach_animatediff(
            self._handle,
            str(mm_path).encode("utf-8"),
            int(video_frames),
            float(effect_multival),
            float(scale_multival),
            int(context_length),
            int(context_stride),
            int(context_overlap),
            str(schedule).encode("utf-8"),
            str(fuse_method).encode("utf-8"),
            1 if closed_loop else 0,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_unet_attach_animatediff")

    def forward(
        self,
        x: Any,
        timesteps: Any,
        context: Any,
        y: Any | None = None,
        *,
        ctx_fp: int = 0,
    ) -> Any:
        import torch

        self._ensure_loaded()
        self._ensure_resumed_for_forward()
        orig_dev = x.device
        orig_dt = x.dtype
        exec_dev = orig_dev if x.is_cuda else torch.device("cuda")

        x_dev = x.detach().to(device=exec_dev).contiguous()
        dt_code = _torch_dtype_code(x_dev.dtype)
        if dt_code < 0:
            x_dev = x_dev.to(dtype=torch.float32)
            dt_code = 0

        ctx_dev = context.detach().to(device=exec_dev, dtype=torch.bfloat16).contiguous()
        if ctx_dev.ndim == 2:
            ctx_dev = ctx_dev.unsqueeze(0)
        b_ctx, l_ctx, _ = ctx_dev.shape

        if y is not None:
            y_dev = y.detach().to(device=exec_dev, dtype=torch.bfloat16).contiguous()
            y_ptr = ctypes.c_void_p(y_dev.data_ptr())
        else:
            y_dev = None
            y_ptr = ctypes.c_void_p(0)

        if isinstance(timesteps, (int, float)):
            ts_list = [float(timesteps)]
        else:
            ts_cpu = timesteps.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            # Collapse identical batch/frame timesteps to 1 float when uniform for fast comparison
            ts_list = ts_cpu.tolist()
        ts_arr = (ctypes.c_float * len(ts_list))(*ts_list)

        n, _, h_in, w_in = x_dev.shape
        out_dev = torch.empty((n, 4, h_in, w_in), device=exec_dev, dtype=x_dev.dtype)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(exec_dev).cuda_stream)

        rc = self._lib.dk_unet_forward_device(
            self._handle,
            ctypes.c_void_p(x_dev.data_ptr()),
            int(dt_code),
            ctypes.cast(ts_arr, ctypes.POINTER(ctypes.c_float)),
            len(ts_list),
            ctypes.c_void_p(ctx_dev.data_ptr()),
            int(b_ctx),
            int(l_ctx),
            ctypes.c_uint64(int(ctx_fp) & 0xFFFFFFFFFFFFFFFF),
            y_ptr,
            ctypes.c_void_p(out_dev.data_ptr()),
            int(dt_code),
            int(n),
            int(h_in),
            int(w_in),
            stream_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_unet_forward_device")
        if orig_dev != exec_dev or orig_dt != out_dev.dtype:
            return out_dev.to(device=orig_dev, dtype=orig_dt)
        return out_dev


class DinksterVaeEngine:
    """2D Image VAE (`AutoencoderKL`) Engine supporting `.safetensors`, `.pt`, `.pth`, and `.ckpt`."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = self._lib.dk_vae_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_vae_engine_create")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_vae_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def z_channels(self) -> int:
        return int(self._lib.dk_vae_z_channels(self._handle))

    def decode(self, z: Any) -> Any:
        """Decodes NCHW latent `[N, C_z, H_lat, W_lat]` -> NCHW image `[N, 3, H_lat*8, W_lat*8]` in `[-1, 1]`."""
        import torch

        orig_dev = z.device
        orig_dt = z.dtype
        exec_dev = orig_dev if z.is_cuda else torch.device("cuda")
        z_dev = z.detach().to(device=exec_dev).contiguous()
        dt_code = _torch_dtype_code(z_dev.dtype)
        if dt_code < 0:
            z_dev = z_dev.to(dtype=torch.float32)
            dt_code = 0

        n, _, h_lat, w_lat = z_dev.shape
        out_dev = torch.empty((n, 3, h_lat * 8, w_lat * 8), device=exec_dev, dtype=z_dev.dtype)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(exec_dev).cuda_stream)

        rc = self._lib.dk_vae_decode_device(
            self._handle,
            ctypes.c_void_p(z_dev.data_ptr()),
            int(dt_code),
            ctypes.c_void_p(out_dev.data_ptr()),
            int(dt_code),
            int(n),
            int(h_lat),
            int(w_lat),
            stream_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_vae_decode_device")
        if orig_dev != exec_dev or orig_dt != out_dev.dtype:
            return out_dev.to(device=orig_dev, dtype=orig_dt)
        return out_dev

    def decode_comfy_bhwc_01(self, z: Any) -> Any:
        """Decodes NCHW latent -> ComfyUI `[N, H, W, 3]` float32 image clamped to `[0, 1]`."""
        img = self.decode(z).float()
        return ((img + 1.0) * 0.5).clamp(0.0, 1.0).movedim(1, -1).contiguous()

    def encode(self, img_nchw: Any) -> Any:
        """Encodes NCHW image `[N, 3, H, W]` in `[-1, 1]` -> posterior mode latent `[N, C_z, H/8, W/8]`."""
        import torch

        orig_dev = img_nchw.device
        orig_dt = img_nchw.dtype
        x_cpu = img_nchw.detach().to(device="cpu", dtype=torch.float32).contiguous()
        n, _, h_img, w_img = x_cpu.shape
        out_cpu = torch.empty((n, self.z_channels, h_img // 8, w_img // 8), dtype=torch.float32, device="cpu")
        rc = self._lib.dk_vae_encode_host_f32(
            self._handle,
            ctypes.cast(x_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            int(n),
            int(h_img),
            int(w_img),
            ctypes.cast(out_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_vae_encode_host_f32")
        return out_cpu.to(device=orig_dev, dtype=orig_dt)


class DinksterFluxEngine(_DinksterUnifiedEngineMixin):
    """Unified Hybrid MMDiT Engine (`Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`) over C-ABI."""

    _ffi_prefix = "flux"
    _supports_window_plan = True

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = None
        self._init_unified_state()

    def _ensure_loaded(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._lib.dk_flux_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_flux_engine_create")
        self._apply_pending_unified_state()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_flux_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def num_resident_blocks(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_flux_engine_num_resident(self._handle))

    def forward(
        self,
        x: Any,
        timestep: Any,
        context: Any,
        y: Any | None = None,
        guidance: Any | None = None,
    ) -> Any:
        import torch

        self._ensure_loaded()
        self._ensure_resumed_for_forward()
        squeeze_t = False
        if x.ndim == 5 and x.shape[2] == 1:
            x = x.squeeze(2)
            squeeze_t = True

        orig_dev = x.device
        orig_dt = x.dtype
        exec_dev = orig_dev if x.is_cuda else torch.device("cuda")

        x_dev = x.detach().to(device=exec_dev).contiguous()
        dt_code = _torch_dtype_code(x_dev.dtype)
        if dt_code < 0:
            x_dev = x_dev.to(dtype=torch.float32)
            dt_code = 0

        b, c_in, h_orig, w_orig = x_dev.shape
        ctx_dev = context.detach().to(device=exec_dev, dtype=torch.bfloat16)
        if ctx_dev.ndim == 2:
            ctx_dev = ctx_dev.unsqueeze(0)
        if ctx_dev.shape[0] == 1 and b > 1:
            ctx_dev = ctx_dev.expand(b, -1, -1)
        ctx_dev = ctx_dev.contiguous()
        s_txt = int(ctx_dev.shape[1])

        if y is not None:
            y_dev = y.detach().to(device=exec_dev, dtype=torch.bfloat16)
            if y_dev.ndim == 1:
                y_dev = y_dev.unsqueeze(0)
            if y_dev.shape[0] == 1 and b > 1:
                y_dev = y_dev.expand(b, -1)
            y_dev = y_dev.contiguous()
            y_ptr = ctypes.c_void_p(y_dev.data_ptr())
        else:
            y_dev = None
            y_ptr = ctypes.c_void_p(0)

        if isinstance(timestep, (int, float)):
            ts_list = [float(timestep)]
        else:
            ts_list = timestep.detach().to(device="cpu", dtype=torch.float32).reshape(-1).tolist()
        ts_arr = (ctypes.c_float * len(ts_list))(*ts_list)

        if guidance is not None:
            if isinstance(guidance, (int, float)):
                g_list = [float(guidance)]
            else:
                g_list = guidance.detach().to(device="cpu", dtype=torch.float32).reshape(-1).tolist()
            g_arr = (ctypes.c_float * len(g_list))(*g_list)
            g_ptr = ctypes.cast(g_arr, ctypes.POINTER(ctypes.c_float))
            g_len = len(g_list)
        else:
            g_arr = None
            g_ptr = ctypes.POINTER(ctypes.c_float)()
            g_len = 0

        out_dev = torch.empty((b, c_in, h_orig, w_orig), device=exec_dev, dtype=x_dev.dtype)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(exec_dev).cuda_stream)

        rc = self._lib.dk_flux_forward_device(
            self._handle,
            ctypes.c_void_p(x_dev.data_ptr()),
            int(dt_code),
            ctypes.cast(ts_arr, ctypes.POINTER(ctypes.c_float)),
            len(ts_list),
            ctypes.c_void_p(ctx_dev.data_ptr()),
            s_txt,
            y_ptr,
            g_ptr,
            g_len,
            ctypes.c_void_p(out_dev.data_ptr()),
            int(dt_code),
            int(b),
            int(h_orig),
            int(w_orig),
            stream_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_flux_forward_device")
        res = out_dev.to(device=orig_dev, dtype=orig_dt) if (orig_dev != exec_dev or orig_dt != out_dev.dtype) else out_dev
        return res.unsqueeze(2) if squeeze_t else res

    def set_pv_skip_eps(self, eps: float | None) -> None:
        self._ensure_loaded()
        rc = self._lib.dk_flux_set_pv_skip_eps(
            self._handle,
            1 if eps is not None else 0,
            float(eps or 0.0),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_flux_set_pv_skip_eps")

    def read_pv_skip_stats(self) -> tuple[int, int]:
        self._ensure_loaded()
        sk = ctypes.c_uint64(0)
        tot = ctypes.c_uint64(0)
        rc = self._lib.dk_flux_read_pv_skip_stats(
            self._handle,
            ctypes.byref(sk),
            ctypes.byref(tot),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_flux_read_pv_skip_stats")
        return int(sk.value), int(tot.value)


class DinksterWanEngine(_DinksterUnifiedEngineMixin):
    """Unified Cross-Attention Video DiT Engine (`Wan 2.1` & `Wan 2.2` `1.3B` / `5B TI2V` / `14B` T2V & I2V)."""

    _ffi_prefix = "wan"
    _supports_window_plan = True

    def __init__(
        self,
        backend: DinksterBackend,
        checkpoint_path: str | Path,
        *,
        out_channels: int | None = None,
    ) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._out_channels = out_channels
        self._handle = None
        self._init_unified_state()

    def _ensure_loaded(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._lib.dk_wan_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_wan_engine_create")
        self._apply_pending_unified_state()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_wan_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def num_resident_blocks(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_wan_engine_num_resident(self._handle))

    def forward(
        self,
        x: Any,
        timestep: Any,
        context: Any,
        clip_fea: Any | None = None,
        *,
        ctx_fp: int = 0,
        out_channels: int | None = None,
    ) -> Any:
        import torch

        self._ensure_loaded()
        self._ensure_resumed_for_forward()
        orig_dev = x.device
        orig_dt = x.dtype
        exec_dev = orig_dev if x.is_cuda else torch.device("cuda")

        x_dev = x.detach().to(device=exec_dev).contiguous()
        dt_code = _torch_dtype_code(x_dev.dtype)
        if dt_code < 0:
            x_dev = x_dev.to(dtype=torch.float32)
            dt_code = 0

        b, c_in, f_orig, h_orig, w_orig = x_dev.shape
        c_out = out_channels or self._out_channels or (48 if c_in >= 48 else 16)

        ctx_dev = context.detach().to(device=exec_dev, dtype=torch.bfloat16).contiguous()
        if ctx_dev.ndim == 2:
            ctx_dev = ctx_dev.unsqueeze(0)
        b_ctx, s_txt, _ = ctx_dev.shape

        if clip_fea is not None and clip_fea.numel() > 0:
            cf_dev = clip_fea.detach().to(device=exec_dev, dtype=torch.bfloat16)
            if cf_dev.ndim == 2:
                cf_dev = cf_dev.unsqueeze(0)
            if cf_dev.shape[0] != b_ctx and cf_dev.shape[0] == 1:
                cf_dev = cf_dev.expand(b_ctx, -1, -1)
            cf_dev = cf_dev.contiguous()
            cf_ptr = ctypes.c_void_p(cf_dev.data_ptr())
            s_clip = int(cf_dev.shape[1])
        else:
            cf_dev = None
            cf_ptr = ctypes.c_void_p(0)
            s_clip = 0

        if isinstance(timestep, (int, float)):
            ts_list = [float(timestep)]
        else:
            ts_list = timestep.detach().to(device="cpu", dtype=torch.float32).reshape(-1).tolist()
        ts_arr = (ctypes.c_float * len(ts_list))(*ts_list)

        out_dev = torch.empty((b, c_out, f_orig, h_orig, w_orig), device=exec_dev, dtype=x_dev.dtype)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(exec_dev).cuda_stream)

        rc = self._lib.dk_wan_forward_device(
            self._handle,
            ctypes.c_void_p(x_dev.data_ptr()),
            int(dt_code),
            ctypes.cast(ts_arr, ctypes.POINTER(ctypes.c_float)),
            len(ts_list),
            ctypes.c_void_p(ctx_dev.data_ptr()),
            int(b_ctx),
            int(s_txt),
            ctypes.c_uint64(int(ctx_fp) & 0xFFFFFFFFFFFFFFFF),
            cf_ptr,
            int(s_clip),
            ctypes.c_void_p(out_dev.data_ptr()),
            int(dt_code),
            int(b),
            int(f_orig),
            int(h_orig),
            int(w_orig),
            stream_ptr,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_forward_device")
        if orig_dev != exec_dev or orig_dt != out_dev.dtype:
            return out_dev.to(device=orig_dev, dtype=orig_dt)
        return out_dev

    def set_pv_skip_eps(self, eps: float | None) -> None:
        self._ensure_loaded()
        rc = self._lib.dk_wan_set_pv_skip_eps(
            self._handle,
            1 if eps is not None else 0,
            float(eps or 0.0),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_set_pv_skip_eps")

    def read_pv_skip_stats(self) -> tuple[int, int]:
        self._ensure_loaded()
        sk = ctypes.c_uint64(0)
        tot = ctypes.c_uint64(0)
        rc = self._lib.dk_wan_read_pv_skip_stats(
            self._handle,
            ctypes.byref(sk),
            ctypes.byref(tot),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_read_pv_skip_stats")
        return int(sk.value), int(tot.value)


def _resolve_host_modules(model_patcher: Any) -> tuple[Any, Any, Any]:
    root_pkg = type(model_patcher).__module__.split(".")[0]
    if root_pkg == "comfy":
        import comfy.model_management as mm
        import comfy.patcher_extension as pe
        import comfy.sampler_helpers as sh

        return mm, pe, sh
    try:
        import dinkster_inference.model_management as mm
        import dinkster_inference.patcher_extension as pe
        import dinkster_inference.sampler_helpers as sh

        return mm, pe, sh
    except ImportError:
        import comfy.model_management as mm
        import comfy.patcher_extension as pe
        import comfy.sampler_helpers as sh

        return mm, pe, sh


class _RustWindowFusedContextHandler:
    """Intercepts `IndexListContextHandler.execute` in `samplers.calc_cond_batch` so all `K`
    multimodal context windows evaluate in ONE `BlockStreamer::run_windows` PCIe pass inside Rust!"""

    def __init__(self, inner_handler: Any) -> None:
        self._inner = inner_handler

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def should_use_context(self, model: Any, conds: Any, x_in: Any, timestep: Any, model_options: dict[str, Any]) -> bool:
        return bool(self._inner.should_use_context(model, conds, x_in, timestep, model_options))

    def execute(
        self,
        calc_cond_batch_outer: Any,
        model: Any,
        conds: Any,
        x_in: Any,
        timestep: Any,
        model_options: dict[str, Any],
    ) -> Any:
        # Fall back to stock Python window loop if a custom per-block ControlNet patch is registered.
        t_opts = model_options.setdefault("transformer_options", {})
        if t_opts.get("patches_replace", {}).get("dit"):
            return self._inner.execute(calc_cond_batch_outer, model, conds, x_in, timestep, model_options)

        if "sample_sigmas" in t_opts and hasattr(self._inner, "set_step"):
            self._inner.set_step(timestep, model_options)
            step_idx = int(getattr(self._inner, "_step", 0))
            auto_inc = False
        else:
            step_idx = int(getattr(self._inner, "_step", 0))
            auto_inc = True
        win_meta = {
            "schedule": str(self._inner.context_schedule.name),
            "fuse_method": str(self._inner.fuse_method.name),
            "context_length": int(self._inner.context_length),
            "context_overlap": int(self._inner.context_overlap),
            "context_stride": int(self._inner.context_stride),
            "closed_loop": bool(self._inner.closed_loop),
            "causal_window_fix": bool(getattr(self._inner, "causal_window_fix", True)),
        }
        t_opts["_dinkster_window_meta"] = (win_meta, step_idx)
        try:
            return calc_cond_batch_outer(model, conds, x_in, timestep, model_options)
        finally:
            t_opts.pop("_dinkster_window_meta", None)
            if auto_inc:
                self._inner._step = step_idx + 1


class _RustGpuNativeWindowContextHandler:
    """Intercepts `IndexListContextHandler.execute` for GPU-native `CompositeWindowPlan` engines
    (`WanEngine`, `ConvUNetEngine`) so all `K` windows + `FP32` accumulate-then-normalize fusion
    execute directly on GPU inside Rust with zero Python slicing/concatenation overhead."""

    def __init__(self, inner_handler: Any) -> None:
        self._inner = inner_handler

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def should_use_context(self, model: Any, conds: Any, x_in: Any, timestep: Any, model_options: dict[str, Any]) -> bool:
        return bool(self._inner.should_use_context(model, conds, x_in, timestep, model_options))

    def execute(
        self,
        calc_cond_batch_outer: Any,
        model: Any,
        conds: Any,
        x_in: Any,
        timestep: Any,
        model_options: dict[str, Any],
    ) -> Any:
        t_opts = model_options.setdefault("transformer_options", {})
        if (
            t_opts.get("patches")
            or t_opts.get("patches_replace")
            or getattr(self._inner, "split_conds_to_windows", False)
            or getattr(self._inner, "cond_retain_index_list", None)
            or getattr(self._inner, "latent_retain_index_list", None)
        ):
            return self._inner.execute(calc_cond_batch_outer, model, conds, x_in, timestep, model_options)
        return calc_cond_batch_outer(model, conds, x_in, timestep, model_options)


def create_dinkster_lora_hook(
    lora_path: str | Path,
    strength_model: float = 1.0,
    strength_clip: float = 0.0,
    keyframes: Any = None,
) -> Any:
    """Creates a ComfyUI `HookGroup` containing a `WeightHook` backed directly by `lora_path` on disk.
    The hook does not load LoRA tensors into Python when `strength_clip == 0`."""
    try:
        import comfy.hooks as c_hooks
        import comfy.utils as c_utils
    except ImportError:
        import dinkster_inference.hooks as c_hooks
        import dinkster_inference.utils as c_utils

    p_str = str(lora_path)
    hook_group = c_hooks.HookGroup()
    hook = c_hooks.WeightHook(strength_model=float(strength_model), strength_clip=float(strength_clip))
    hook._dinkster_lora_path = p_str
    _DINKSTER_HOOK_REF_PATHS[hook.hook_ref] = p_str
    if abs(float(strength_clip)) > 1e-8:
        hook.weights = c_utils.load_torch_file(p_str, safe_load=True)
    else:
        hook.weights = {}
    if keyframes is not None:
        hook.hook_keyframe = keyframes
    hook_group.add(hook)
    return hook_group


def apply_dinkster_spatial_tiling(
    model_patcher: Any,
    *,
    tile_h: int = 0,
    tile_w: int = 0,
    overlap_h: int = 16,
    overlap_w: int = 16,
    wrap_h: bool = False,
    wrap_w: bool = False,
    fuse_method: str = "pyramid",
) -> Any:
    """Clones a Dinkster `ModelPatcher` and configures GPU-native 2D Spatial MultiDiffusion / seamless
    wrap-around tiling (`CompositeWindowPlan`) in latent units (`tile_h=128` -> `1024px` tile)."""
    cloned = model_patcher.clone()
    cloned.model_options = dict(cloned.model_options)
    if tile_h > 0 or tile_w > 0:
        cloned.model_options["_dinkster_spatial_window"] = {
            "tile_h": int(tile_h),
            "tile_w": int(tile_w),
            "overlap_h": int(overlap_h),
            "overlap_w": int(overlap_w),
            "wrap_h": bool(wrap_h),
            "wrap_w": bool(wrap_w),
            "spatial_fuse_method": str(fuse_method),
        }
    else:
        cloned.model_options.pop("_dinkster_spatial_window", None)
    return cloned


class _LoraHookSource:
    """Descriptor for a LoRA file path or for pairs given as byte ranges of files."""

    __slots__ = ("sig_key", "spec")

    def __init__(self, sig_key: Any, spec: dict[str, Any]) -> None:
        self.sig_key = sig_key
        self.spec = spec

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _LoraHookSource) and self.sig_key == other.sig_key

    def __hash__(self) -> int:
        return hash(self.sig_key)


_LORA_PAIR_DTYPE_NAMES = {"torch.bfloat16": "BF16", "torch.float16": "F16", "torch.float32": "F32"}


def _path_of_open_file(file_ref: Any) -> str | None:
    """The path of the file behind the `file_ref` of a `TensorFileSlice`: an open file object,
    or the handle of a file comfy-aimdo mapped. `None` for a file that has no path."""
    if not isinstance(file_ref, int):
        name = getattr(file_ref, "name", None)
        return name if isinstance(name, str) and os.path.isfile(name) else None
    try:
        if os.name == "nt":
            buf = ctypes.create_unicode_buffer(32768)
            n = ctypes.windll.kernel32.GetFinalPathNameByHandleW(
                ctypes.c_void_p(file_ref), buf, len(buf), 0
            )
            path = buf.value if 0 < n < len(buf) else None
        else:
            path = os.readlink(f"/proc/self/fd/{file_ref}")
    except (OSError, AttributeError):
        return None
    return path if path and os.path.isfile(path) else None


def _matches_lora_bytes(t: Any, path: str, offset: int) -> bool:
    # Inference tensors have no version counter. Even a normal tensor can be
    # changed through an alias without changing its storage or version.
    size = t.numel() * t.element_size()
    buf = bytearray(min(size, 1 << 20))
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            pos = 0
            while pos < size:
                if size - pos < len(buf):
                    del buf[size - pos:]
                if f.readinto(buf) != len(buf):
                    return False
                if buf != (ctypes.c_ubyte * len(buf)).from_address(t.data_ptr() + pos):
                    return False
                pos += len(buf)
    except OSError:
        return False
    return True


def _tensor_file_source(t: Any) -> tuple[str, int, int, str, list[int]] | None:
    """`(path, offset, length, dtype, shape)` when `t` is exactly one tensor of a file.

    ComfyUI and dinkster-inference record on each tensor they load which bytes of which file
    it is (`_comfy_tensor_file_slice`). The runtime reads such a tensor from the file itself,
    which lets it read the tensor again later."""
    dt_name = _LORA_PAIR_DTYPE_NAMES.get(str(t.dtype))
    if dt_name is None or t.device.type != "cpu" or not t.is_contiguous() or t.storage_offset() != 0:
        return None
    info = getattr(t.untyped_storage(), "_comfy_tensor_file_slice", None)
    size = int(t.numel() * t.element_size())
    if info is None or int(info.size) != size or size == 0:
        return None
    path = _path_of_open_file(info.file_ref)
    if path is None or t.is_neg() or not _matches_lora_bytes(t, path, int(info.offset)):
        return None
    return path, int(info.offset), size, dt_name, [int(d) for d in t.shape]


_SPILLED_LORA_DIR: str | None = None
# LoRAs written to a file of `_SPILLED_LORA_DIR`, by the `id()` of their tensors in pair order:
# weak references to those tensors, the file, and each tensor's (offset, length, dtype, shape).
_SPILLED_LORAS: dict[tuple[int, ...], tuple[list[Any], str, list[tuple[int, int, str, list[int]]]]] = {}


def _write_lora_pairs_to_file(
    raw_pairs: list[tuple[str, Any, Any, Any]],
) -> list[tuple[tuple[str, int, int, str, list[int]], tuple[str, int, int, str, list[int]]]]:
    """Writes the factors of `raw_pairs` to one file and returns, per pair, the
    `(path, offset, length, dtype, shape)` of its down and of its up factor.

    The runtime reads a LoRA from files only, so that it can read it again after giving
    memory back. A LoRA ComfyUI holds in tensors with no file behind them, such as one a
    node computed, is written to an immutable snapshot. Reuse it only while the factors
    still match. Older hooks can keep reading their own snapshot until process exit."""
    import torch

    def factor(t: Any) -> tuple[Any, str]:
        dt_name = _LORA_PAIR_DTYPE_NAMES.get(str(t.dtype))
        c = t.detach().to(device="cpu").resolve_neg()
        if dt_name is None:
            c, dt_name = c.to(dtype=torch.float32), "F32"
        return c.contiguous(), dt_name

    global _SPILLED_LORA_DIR
    tensors = [t for _, up_t, down_t, _ in raw_pairs for t in (down_t, up_t)]
    key = tuple(id(t) for t in tensors)
    held = _SPILLED_LORAS.get(key)
    if held is not None:
        refs, path, slices = held
        for t, ref, (offset, _, dtype, shape) in zip(tensors, refs, slices):
            if ref() is not t or list(t.shape) != shape:
                held = None
                break
            c, dt_name = factor(t)
            if dt_name != dtype or not _matches_lora_bytes(c, path, offset):
                held = None
                break
    if held is None:
        for dead in [k for k, v in _SPILLED_LORAS.items() if any(ref() is None for ref in v[0])]:
            del _SPILLED_LORAS[dead]
        if _SPILLED_LORA_DIR is None:
            _SPILLED_LORA_DIR = tempfile.mkdtemp(prefix="dinkster-runtime-lora-")
            atexit.register(shutil.rmtree, _SPILLED_LORA_DIR, ignore_errors=True)
        fd, path = tempfile.mkstemp(suffix=".lora", dir=_SPILLED_LORA_DIR)
        slices: list[tuple[int, int, str, list[int]]] = []
        offset = 0
        with os.fdopen(fd, "wb") as f:
            for t in tensors:
                c, dt_name = factor(t)
                size = int(c.numel() * c.element_size())
                if size:
                    f.write((ctypes.c_ubyte * size).from_address(c.data_ptr()))
                slices.append((offset, size, dt_name, [int(d) for d in c.shape]))
                offset += size
        held = ([weakref.ref(t) for t in tensors], path, slices)
        _SPILLED_LORAS[key] = held
    _, path, slices = held
    return [((path, *slices[2 * i]), (path, *slices[2 * i + 1])) for i in range(len(raw_pairs))]


def _scalar_alpha(alpha_v: Any) -> float | None:
    if alpha_v is None:
        return None
    if hasattr(alpha_v, "item"):
        return float(alpha_v.item())
    return float(alpha_v)


def _build_lora_source(
    sig_prefix: Any,
    raw_pairs: list[tuple[str, Any, Any, Any]],
) -> _LoraHookSource | None:
    """Builds a `_LoraHookSource` from `(module_key, up_t, down_t, alpha_v)` tuples, with the
    pairs as byte ranges of files: of the files the tensors were loaded from when every pair
    is two tensors of one file, otherwise of a file the tensors are written to."""
    if not raw_pairs:
        return None
    sources: list[Any] = [
        (_tensor_file_source(down_t), _tensor_file_source(up_t)) for _, up_t, down_t, _ in raw_pairs
    ]
    if any(a is None or b is None or a[0] != b[0] for a, b in sources):
        sources = _write_lora_pairs_to_file(raw_pairs)
    pair_descs: list[dict[str, Any]] = []
    ident: list[Any] = []
    for (base_k, _, _, alpha_v), (a_src, b_src) in zip(raw_pairs, sources):
        alpha_f = _scalar_alpha(alpha_v)
        entry: dict[str, Any] = {
            "module": base_k,
            "file": a_src[0],
            "a_offset": a_src[1],
            "a_len": a_src[2],
            "a_dtype": a_src[3],
            "a_shape": a_src[4],
            "b_offset": b_src[1],
            "b_len": b_src[2],
            "b_dtype": b_src[3],
            "b_shape": b_src[4],
        }
        if alpha_f is not None:
            entry["alpha"] = alpha_f
        pair_descs.append(entry)
        ident.append((base_k, *a_src[:4], tuple(a_src[4]), *b_src[1:4], tuple(b_src[4]), alpha_f))
    sig_key = ("file_pairs", sig_prefix, len(pair_descs), hash(tuple(ident)))
    return _LoraHookSource(sig_key, {"pairs": pair_descs})


def _resolve_weight_hook_source(hook: Any) -> _LoraHookSource | None:
    direct = getattr(hook, "_dinkster_lora_path", None)
    if direct and os.path.exists(str(direct)):
        p = str(direct)
        return _LoraHookSource(("path", p), {"path": p})
    href = getattr(hook, "hook_ref", None)
    if href is not None:
        ref_path = _DINKSTER_HOOK_REF_PATHS.get(href)
        if ref_path and os.path.exists(ref_path):
            return _LoraHookSource(("path", ref_path), {"path": ref_path})
    weights = getattr(hook, "weights", None)
    if not isinstance(weights, dict) or not weights:
        return None
    import torch

    first_val = next(iter(weights.values()))
    sig_prefix = id(getattr(hook, "hook_ref", hook))
    raw_pairs: list[tuple[str, Any, Any, Any]] = []
    if isinstance(first_val, torch.Tensor):
        downs: dict[str, Any] = {}
        ups: dict[str, Any] = {}
        alphas: dict[str, Any] = {}
        down_sfx = (".lora_down.weight", ".lora_A.weight", ".lora.down.weight", ".down.weight")
        up_sfx = (".lora_up.weight", ".lora_B.weight", ".lora.up.weight", ".up.weight")
        for k_raw, val in weights.items():
            if not isinstance(val, torch.Tensor):
                continue
            ks = str(k_raw)
            matched = False
            for sfx in down_sfx:
                if ks.endswith(sfx):
                    downs[ks[: -len(sfx)]] = val
                    matched = True
                    break
            if matched:
                continue
            for sfx in up_sfx:
                if ks.endswith(sfx):
                    ups[ks[: -len(sfx)]] = val
                    matched = True
                    break
            if not matched and ks.endswith(".alpha"):
                alphas[ks[: -len(".alpha")]] = val
        for base_k, down_t in downs.items():
            up_t = ups.get(base_k)
            if up_t is not None:
                raw_pairs.append((base_k, up_t, down_t, alphas.get(base_k)))
        return _build_lora_source(sig_prefix, raw_pairs)

    for target_k, patch_data in weights.items():
        w_tup = getattr(patch_data, "weights", None)
        if isinstance(w_tup, (tuple, list)) and len(w_tup) >= 2:
            up_t, down_t = w_tup[0], w_tup[1]
            alpha_v = w_tup[2] if len(w_tup) > 2 else None
            base_k = str(target_k)[:-7] if str(target_k).endswith(".weight") else str(target_k)
            if isinstance(up_t, torch.Tensor) and isinstance(down_t, torch.Tensor):
                raw_pairs.append((base_k, up_t, down_t, alpha_v))
    return _build_lora_source(sig_prefix, raw_pairs)


def _group_adapter_pairs_by_strength(
    sig_tag: Any,
    items: list[tuple[str, float, Any, Any, Any]],
) -> list[tuple[_LoraHookSource, float]]:
    """Groups `(base_k, strength, up_t, down_t, alpha_v)` into non-colliding hook buckets."""
    buckets: list[tuple[float, dict[str, tuple[Any, Any, Any]]]] = []
    index_by_strength: dict[float, list[int]] = {}
    for base_k, strength, up_t, down_t, alpha_v in items:
        s_key = round(float(strength), 6)
        placed = False
        for b_idx in index_by_strength.get(s_key, ()):
            b_map = buckets[b_idx][1]
            if base_k not in b_map:
                b_map[base_k] = (up_t, down_t, alpha_v)
                placed = True
                break
        if not placed:
            new_idx = len(buckets)
            buckets.append((s_key, {base_k: (up_t, down_t, alpha_v)}))
            index_by_strength.setdefault(s_key, []).append(new_idx)
    out: list[tuple[_LoraHookSource, float]] = []
    for slot_idx, (s_val, b_map) in enumerate(buckets):
        pairs = [(bk, u, d, a) for bk, (u, d, a) in b_map.items()]
        src = _build_lora_source((sig_tag, slot_idx, s_val), pairs)
        if src is not None:
            out.append((src, float(s_val)))
    return out


def _extract_patcher_static_adapters(
    model_patcher: Any,
    *,
    include_patches: bool = True,
    include_bypass_injections: bool = True,
) -> list[tuple[_LoraHookSource, float]]:
    """Extracts static `LoraLoader` (`model.patches`) and/or `LoraLoaderBypass`
    (`model.injections['bypass_lora']`) attached onto a `ModelPatcher` as zero-copy in-memory
    descriptors."""
    import torch

    out: list[tuple[_LoraHookSource, float]] = []
    patches = getattr(model_patcher, "patches", None) if include_patches else None
    if isinstance(patches, dict) and patches:
        items: list[tuple[str, float, Any, Any, Any]] = []
        for target_k, plist in patches.items():
            base_k = str(target_k)[:-7] if str(target_k).endswith(".weight") else str(target_k)
            for entry in plist:
                if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                    continue
                strength = float(entry[0]) * float(entry[2] if len(entry) > 2 else 1.0)
                adapter = entry[1]
                w_tup = getattr(adapter, "weights", None)
                if isinstance(w_tup, (tuple, list)) and len(w_tup) >= 2:
                    up_t, down_t = w_tup[0], w_tup[1]
                    alpha_v = w_tup[2] if len(w_tup) > 2 else None
                    if isinstance(up_t, torch.Tensor) and isinstance(down_t, torch.Tensor):
                        items.append((base_k, strength, up_t, down_t, alpha_v))
        out.extend(_group_adapter_pairs_by_strength(("patches", getattr(model_patcher, "patches_uuid", None)), items))

    injs = (getattr(model_patcher, "injections", {}).get("bypass_lora") or []) if include_bypass_injections else []
    for inj_i, inj in enumerate(injs):
        fn_inj = getattr(inj, "inject", None)
        closure = getattr(fn_inj, "__closure__", None) or ()
        for cell in closure:
            mgr = cell.cell_contents
            adapters_map = getattr(mgr, "adapters", None)
            if isinstance(adapters_map, dict) and adapters_map:
                b_items: list[tuple[str, float, Any, Any, Any]] = []
                for target_k, (adapter, strength) in adapters_map.items():
                    base_k = str(target_k)[:-7] if str(target_k).endswith(".weight") else str(target_k)
                    w_tup = getattr(adapter, "weights", None)
                    if isinstance(w_tup, (tuple, list)) and len(w_tup) >= 2:
                        up_t, down_t = w_tup[0], w_tup[1]
                        alpha_v = w_tup[2] if len(w_tup) > 2 else None
                        if isinstance(up_t, torch.Tensor) and isinstance(down_t, torch.Tensor):
                            b_items.append((base_k, float(strength), up_t, down_t, alpha_v))
                out.extend(_group_adapter_pairs_by_strength(("bypass_inj", inj_i, id(mgr)), b_items))
    return out


_H3_HOOKED_LINEAR = re.compile(r"^blocks\.\d+\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)$")
_H3_REFINER_LINEAR = re.compile(
    r"^(condition_proj|token_refiner\.blocks\.\d+\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2))$"
)


def _plain_lora_factors(adapter: Any) -> tuple[Any, Any, Any] | None:
    """Returns `(up, down, alpha)` when `adapter` is a low-rank pair with nothing else attached."""
    import torch

    w_tup = getattr(adapter, "weights", None)
    if not isinstance(w_tup, (tuple, list)) or len(w_tup) < 2:
        return None
    up_t, down_t = w_tup[0], w_tup[1]
    if not isinstance(up_t, torch.Tensor) or not isinstance(down_t, torch.Tensor):
        return None
    # A mid tensor, a DoRA scale or a reshape changes the patch beyond `up @ down`.
    if any(extra is not None for extra in w_tup[3:6]):
        return None
    return up_t, down_t, (w_tup[2] if len(w_tup) > 2 else None)


def _classify_h3_static_patches(
    model_patcher: Any,
    *,
    merge_static_patches: bool = False,
) -> tuple[list[tuple[_LoraHookSource, float, bool]] | None, list[str]]:
    """Accounts for every static patch on a MiniMax H3 `ModelPatcher`.

    Returns the in-memory descriptors of the text refiner's pairs (`None` when there are none),
    tagging normal `model.patches` with `force_bypass = not merge_static_patches` and
    `Load LoRA (Bypass)` injections with `force_bypass = True`, plus any unsupported patch reasons.
    """
    unsupported: list[str] = []
    refiner_patch_items: list[tuple[str, float, Any, Any, Any]] = []
    refiner_bypass_items: list[tuple[str, float, Any, Any, Any]] = []
    patches = getattr(model_patcher, "patches", None) or {}
    for target_k, plist in patches.items():
        if not isinstance(target_k, str):
            unsupported.append(f"{target_k!r}: patch on a slice of a weight")
            continue
        bare = target_k[len("diffusion_model.") :] if target_k.startswith("diffusion_model.") else target_k
        if not bare.endswith(".weight"):
            unsupported.append(f"{target_k}: not a linear weight")
            continue
        bare = bare[: -len(".weight")]
        hooked = _H3_HOOKED_LINEAR.match(bare) is not None
        in_refiner = _H3_REFINER_LINEAR.match(bare) is not None
        if not hooked and not in_refiner:
            unsupported.append(f"{target_k}: not a weight the engine patches")
            continue
        for entry in plist:
            factors = _plain_lora_factors(entry[1]) if isinstance(entry, (tuple, list)) and len(entry) > 1 else None
            if factors is None:
                unsupported.append(f"{target_k}: {type(entry[1]).__name__ if len(entry) > 1 else 'patch'} is not a plain low-rank pair")
                continue
            if any(extra is not None for extra in entry[3:5]):
                unsupported.append(f"{target_k}: patch with an offset or a weight function")
                continue
            if not in_refiner:
                continue
            up_t, down_t, alpha_v = factors
            strength = float(entry[0]) * float(entry[2] if len(entry) > 2 else 1.0)
            refiner_patch_items.append((bare, strength, up_t, down_t, alpha_v))
    for inj in getattr(model_patcher, "injections", {}).get("bypass_lora") or []:
        for cell in getattr(getattr(inj, "inject", None), "__closure__", None) or ():
            adapters_map = getattr(cell.cell_contents, "adapters", None)
            if not isinstance(adapters_map, dict):
                continue
            for target_k, (adapter, strength) in adapters_map.items():
                bare = str(target_k)
                bare = bare[len("diffusion_model.") :] if bare.startswith("diffusion_model.") else bare
                bare = bare[: -len(".weight")] if bare.endswith(".weight") else bare
                hooked = _H3_HOOKED_LINEAR.match(bare) is not None
                in_refiner = _H3_REFINER_LINEAR.match(bare) is not None
                if not hooked and not in_refiner:
                    unsupported.append(f"{target_k}: bypass adapter outside the blocks' and refiner's linears")
                    continue
                factors = _plain_lora_factors(adapter)
                if factors is None:
                    unsupported.append(f"{target_k}: bypass {type(adapter).__name__} is not a plain low-rank pair")
                    continue
                if in_refiner:
                    up_t, down_t, alpha_v = factors
                    refiner_bypass_items.append((bare, float(strength), up_t, down_t, alpha_v))
    if unsupported or (not refiner_patch_items and not refiner_bypass_items):
        return None, unsupported

    out: list[tuple[_LoraHookSource, float, bool]] = []
    if refiner_patch_items:
        for src, sm in _group_adapter_pairs_by_strength(
            ("h3_refiner_patches", getattr(model_patcher, "patches_uuid", None)),
            refiner_patch_items,
        ):
            out.append((src, sm, not merge_static_patches))
    if refiner_bypass_items:
        for src, sm in _group_adapter_pairs_by_strength(
            ("h3_refiner_bypass", getattr(model_patcher, "patches_uuid", None)),
            refiner_bypass_items,
        ):
            out.append((src, sm, True))
    return (out or None), []


def _extract_attn_meta(default_attn_meta: dict[str, Any], transformer_options: dict[str, Any]) -> dict[str, Any]:
    meta = dict(default_attn_meta)
    # Auto-detect `BlockSparseAttention` (`SparseAttnPatch`) if attached to `transformer_options`.
    attn1_patch = transformer_options.get("patches_replace", {}).get("attn1", {}).get("main")
    if attn1_patch is not None and hasattr(attn1_patch, "tau"):
        meta["use_sol"] = True
        meta["sol_tau"] = float(getattr(attn1_patch, "tau", 1.0))
        meta["sol_topk"] = float(getattr(attn1_patch, "topk_ratio", 0.0) or 0.0)
        meta["sol_min_tokens"] = int(getattr(attn1_patch, "min_tokens", 1024))
        dense_set = getattr(attn1_patch, "dense_blocks", set()) or set()
        if dense_set:
            meta["sol_dense_blocks"] = ",".join(str(x) for x in sorted(dense_set))
    return meta


def _batch_lane(value: Any, lane: int, batch: int) -> Any:
    """Lane `lane` of a tensor batched over `batch` samples, keeping its batch dimension. A
    tensor shared by every lane (or `None`) is returned as it is."""
    if batch <= 1 or value is None or not hasattr(value, "shape"):
        return value
    if value.ndim == 0 or int(value.shape[0]) != batch:
        return value
    return value[lane : lane + 1]


def _run_batch_lanes(batch: int, run_lane: Any) -> Any:
    """Runs an engine that computes one sample per call once per sample and joins the results.
    `MiniMax-H3` and `LTX-2` take no batch count, so a batched call would otherwise compute
    lane 0 and return the other lanes unwritten."""
    if batch <= 1:
        return run_lane(0)
    import torch

    outs = [run_lane(i) for i in range(batch)]
    if isinstance(outs[0], (list, tuple)):
        return [
            None if outs[0][k] is None else torch.cat([o[k] for o in outs], dim=0)
            for k in range(len(outs[0]))
        ]
    return torch.cat(outs, dim=0)


_AIMDO_POLL_WARNED = False


def _aimdo_read_free_memory_again(device: Any) -> None:
    """Makes comfy-aimdo read the device's free memory on its next allocation.

    comfy-aimdo reads free device memory at most once every 2 s and in between adds up only
    the allocations it makes itself. Memory a Rust engine gives back is not one of those,
    so a model loaded within 2 s of the last reading is held to the memory that was free
    while the engine still had the card: each page it maps costs it one off its limit.
    Measured on MiniMax-H3 at 8 GiB, the video VAE ran in 1.5 GiB of 7 GiB free and its
    decode took 7.6 s where stock ComfyUI takes 4.0 s.

    comfy-aimdo 0.6 has no call for this, so the time of its last reading is cleared in its
    device context after the fields around it are checked against values it reports.
    Linux only: the Windows build decides from the WDDM budget on its own timer.
    """
    global _AIMDO_POLL_WARNED
    try:
        if not sys.platform.startswith("linux"):
            return
        import comfy_aimdo.control as control
        import torch

        if control.lib is None:
            return
        index = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        ctx = control.get_devctx(index)
        # int device id, then eight 8-byte fields from offset 8: capacity, two headrooms, the
        # async clamp, recorded usage, usage at the last reading, the deficit then, its time.
        fields = (ctypes.c_uint64 * 8).from_address(ctx + 8)
        device_id = ctypes.c_int.from_address(ctx).value
        capacity, recorded, read_at = fields[0], fields[4], fields[7]
        now_ms = int(time.time() * 1000)
        if (
            device_id != index
            or capacity != torch.cuda.get_device_properties(index).total_memory
            or recorded != control.lib.get_total_vram_usage(ctx)
            or not (read_at == 0 or now_ms - 7 * 86400 * 1000 < read_at <= now_ms + 1000)
        ):
            raise RuntimeError("its device context is not laid out as in comfy-aimdo 0.6")
        fields[7] = 0
    except Exception as exc:
        if not _AIMDO_POLL_WARNED:
            _AIMDO_POLL_WARNED = True
            logging.warning(
                "dinkster-runtime could not make comfy-aimdo read free device memory again (%s); "
                "a model loaded right after the engine gives memory back may run short of it",
                exc,
            )


class _EngineResidencyModel:
    """Stands where ComfyUI expects the torch module of a loaded model."""


class _EngineResidency:
    """What ComfyUI's model management needs to see of a Rust engine's device memory.

    ComfyUI frees device memory by walking `current_loaded_models` and unloading entries.
    An engine that is not in that list keeps its memory while a VAE or text encoder that
    runs after it fails to allocate. This object is the engine's entry: it reports the
    bytes the engine holds on the device and parks the engine when ComfyUI unloads it.
    The engine maps itself again on its next forward call.
    """

    parent = None

    def __init__(self, engine: Any, load_device: Any, offload_device: Any) -> None:
        self.engine = engine
        self.load_device = load_device
        self.offload_device = offload_device
        self.model = _EngineResidencyModel()
        self.clone_base_uuid = uuid.uuid4()
        self._resident_bytes = 0

    def loaded_size(self) -> int:
        # A parked engine can still hold weights a park left on its device, so what it has
        # mapped is asked for where the engine can say. One that cannot holds nothing parked.
        mapped = getattr(self.engine, "mapped_vmm_bytes", None)
        if mapped is None and getattr(self.engine, "is_parked", False):
            return 0
        held = int(self.engine.backend.allocated_vmm_bytes) if mapped is None else int(mapped)
        self._resident_bytes = max(self._resident_bytes, held)
        return held

    def model_size(self) -> int:
        return max(self._resident_bytes, self.loaded_size())

    def current_loaded_device(self) -> Any:
        return self.load_device

    def is_dynamic(self) -> bool:
        return False

    def is_clone(self, other: Any) -> bool:
        return other is self

    def partially_unload(self, device_to: Any, memory_to_free: int = 0, force_patch_weights: bool = False) -> int:
        # A request for part of the memory moves that many weights off the device and leaves the
        # rest in place; the engine is parked only when that does not free enough.
        began = time.perf_counter()
        if 0 < memory_to_free and not getattr(self.engine, "is_parked", False):
            freed = self.engine.backend.reclaim_vram(memory_to_free)
            if freed >= memory_to_free:
                _aimdo_read_free_memory_again(self.load_device)
                logging.info(
                    "dinkster-runtime engine gave ComfyUI %.0f MiB of %.0f MiB asked in %.2f s and stays loaded, backend holds %.0f MiB",
                    freed / 2**20,
                    memory_to_free / 2**20,
                    time.perf_counter() - began,
                    self.engine.backend.allocated_vmm_bytes / 2**20,
                )
                return freed
        else:
            freed = 0
        park = getattr(self.engine, "park_to_host", None)
        freed += int(park()) if park is not None else 0
        if freed > 0:
            _aimdo_read_free_memory_again(self.load_device)
        logging.info(
            "dinkster-runtime engine parked for ComfyUI: freed %.0f MiB of %.0f MiB asked in %.2f s, backend still holds %.0f MiB",
            freed / 2**20,
            memory_to_free / 2**20,
            time.perf_counter() - began,
            self.engine.backend.allocated_vmm_bytes / 2**20,
        )
        return freed

    def detach(self, unpatch_all: bool = True) -> None:
        self.partially_unload(self.offload_device)


def _comfy_engine_residency(mm: Any, engine: Any, load_device: Any, offload_device: Any) -> Any:
    """Returns the engine's entry in ComfyUI's loaded-model list, adding it when absent."""
    residency = getattr(engine, "_comfy_residency", None)
    if residency is None:
        residency = _EngineResidency(engine, load_device, offload_device)
        engine._comfy_residency = residency
    for loaded in mm.current_loaded_models:
        if loaded.model is residency:
            loaded.currently_used = True
            return loaded
    loaded = mm.LoadedModel(residency)
    loaded.real_model = weakref.ref(residency.model)
    loaded.model_finalizer = weakref.finalize(residency.model, mm.cleanup_models)
    loaded.model_finalizer.atexit = False
    mm.current_loaded_models.insert(0, loaded)
    return loaded


def _host_model_reclaimer(mm: Any) -> Any:
    """What a backend calls when it is refused device memory while one of its models runs."""

    def _free_host_models(nbytes: int) -> int:
        # An engine was refused memory part way through a call: the models ComfyUI keeps loaded
        # are idle while it runs, so they go before the engine gives up weights of its own.
        import torch

        device = mm.get_torch_device()
        before = torch.cuda.mem_get_info(device)[0]
        engines = [m for m in mm.current_loaded_models if isinstance(m.model, _EngineResidency)]
        mm.free_memory(mm.get_free_memory(device) + nbytes, device, keep_loaded=engines)
        mm.soft_empty_cache()
        dev = torch.device(device)
        idx = 0 if dev.index is None else int(dev.index)
        lib = _get_ffi()
        if hasattr(lib, "dk_report_inproc_external_vram_bytes") and torch.cuda.is_initialized():
            try:
                lib.dk_report_inproc_external_vram_bytes(idx, max(int(torch.cuda.memory_reserved(idx)), 0))
            except Exception:
                pass
        freed = max(torch.cuda.mem_get_info(device)[0] - before, 0)
        logging.info("dinkster-runtime asked ComfyUI for %.0f MiB while an engine ran and got %.0f MiB", nbytes / 2**20, freed / 2**20)
        return freed

    return _free_host_models


def _share_host_ram_with_application(mm: Any) -> None:
    """Has the runtime treat the host memory its weights hold as ComfyUI treats its pinned copies.

    ComfyUI keeps page-locked copies of weights while `max(RAM_CACHE_HEADROOM / 2, 2 GiB)` of
    host memory stays available (`ensure_pin_budget`), and when available memory falls under
    `RAM_CACHE_HEADROOM` its executor frees those copies (`free_pins`) before it drops cached
    node outputs. The runtime's host copies of weights take the same two rules: it keeps the
    same amount available, and `free_pins` also takes memory from the runtime's idle weights
    when ComfyUI's own pins did not free enough. Without the second rule a workflow whose
    weights the runtime holds loses its cached conditioning under memory pressure and encodes
    the prompt again.
    """
    lib = _get_ffi()
    if not hasattr(lib, "dk_host_ram_pool_release"):
        return
    memory_management = sys.modules.get(mm.__name__.rpartition(".")[0] + ".memory_management")
    cache_headroom = int(getattr(memory_management, "RAM_CACHE_HEADROOM", 0) or 0)
    lib.dk_host_ram_pool_set_headroom_bytes(max(cache_headroom // 2, 0))

    free_pins = getattr(mm, "free_pins", None)
    if free_pins is None or getattr(free_pins, "frees_dinkster_runtime_weights", False):
        return

    def free_pins_and_runtime_weights(size: Any, *args: Any, **kwargs: Any) -> Any:
        freed = free_pins(size, *args, **kwargs)
        if freed < size:
            freed += int(lib.dk_host_ram_pool_release(int(size - freed)))
        return freed

    free_pins_and_runtime_weights.frees_dinkster_runtime_weights = True
    mm.free_pins = free_pins_and_runtime_weights


_SHARED_DEVICE_BACKENDS: dict[int, DinksterBackend] = {}


def shared_device_backend(mm: Any, device: Any | None = None) -> DinksterBackend:
    """Returns the shared whole-card `DinksterBackend` for `device` (defaulting to
    `mm.get_torch_device()`), warming torch's first kernel and matrix multiplications once
    before the first engine places weights on that device."""
    import torch

    _share_host_ram_with_application(mm)
    if device is None:
        device = mm.get_torch_device()
    dev = torch.device(device)
    idx = 0 if dev.index is None else int(dev.index)
    existing = _SHARED_DEVICE_BACKENDS.get(idx)
    if existing is not None and getattr(existing, "_handle", None):
        return existing

    x = torch.ones((64, 64), device=dev)
    torch.count_nonzero(x)
    for dtype in (torch.float32, torch.bfloat16):
        y = x.to(dtype)
        torch.matmul(y, y)
    torch.cuda.synchronize(dev)
    del x, y

    budget_gib = torch.cuda.mem_get_info(dev)[1] / (1024**3)
    be = DinksterBackend(budget_gib=budget_gib, device_ordinal=idx)
    be.set_host_reclaimer(_host_model_reclaimer(mm))
    _SHARED_DEVICE_BACKENDS[idx] = be
    return be


def read_file_ahead(checkpoint_path: str | Path) -> None:
    """Starts reading a checkpoint into the system's file cache and returns at once.

    An engine is created at the first sampler call, when the shape is known, and reads its
    checkpoint then. Called as soon as the file is known, such as when a workflow is validated,
    this has the disk read it while the text encoder and the rest of the graph run.
    """
    _get_ffi().dk_read_file_ahead(str(checkpoint_path).encode("utf-8"))


def patch_dinkster_model(
    model_patcher: Any,
    checkpoint_path: str | Path,
    *,
    lora_path: str | Path | None = None,
    lora_strength: float = 1.0,
    budget_gib: float | None = None,
    backend: DinksterBackend | None = None,
    attn_mode: str = "ck_int8",
    sol_tau: float = 1.0,
    sol_topk: float = 0.0,
    sol_dense_blocks: str = "0,1",
    sol_start: float = 0.0,
    sol_end: float = 1.0,
    extra_vmm_headroom_bytes: int = 0,
    animatediff_path: str | Path | None = None,
    animatediff_config: dict[str, Any] | None = None,
    lora_merge_mode: str | None = None,
) -> tuple[Any, Any]:
    """Clones a `dinkster-inference` or `ComfyUI` (`comfy`) `ModelPatcher` and routes execution
    through `dinkster-runtime` (`MiniMaxH3`, `LTXAV`, `UNetModel` + `AnimateDiff`, `Flux`, `WanModel`).
    """
    default_lora_merge_mode = (
        lora_merge_mode
        if lora_merge_mode is not None
        else os.environ.get("DINKSTER_LORA_MERGE_MODE", "bypass")
    ).strip()
    if default_lora_merge_mode not in ("bypass", "on_arrival", "merged_host"):
        raise ValueError(
            f"Unsupported lora_merge_mode={default_lora_merge_mode!r}; expected 'bypass', 'on_arrival', or 'merged_host'"
        )
    mm, pe, sh = _resolve_host_modules(model_patcher)
    _share_host_ram_with_application(mm)
    read_file_ahead(checkpoint_path)

    if backend is not None:
        owned_backend = backend
        owned_backend.set_host_reclaimer(_host_model_reclaimer(mm))
    elif budget_gib is None:
        owned_backend = shared_device_backend(mm, mm.get_torch_device())
    else:
        owned_backend = DinksterBackend(budget_gib=budget_gib)
        owned_backend.set_host_reclaimer(_host_model_reclaimer(mm))
    use_sol = attn_mode in ("sol_flash", "sol_sdpa", "sol_ck_int8", "sol_comfy_kitchen_int8")
    dense_str = "ck_int8" if "ck_int8" in attn_mode or "comfy_kitchen" in attn_mode else "flash"
    default_attn_meta = {
        "dense": dense_str,
        "use_sol": use_sol,
        "sol_tau": float(sol_tau),
        "sol_topk": float(sol_topk),
        "sol_start": float(sol_start),
        "sol_end": float(sol_end),
        "sol_dense_blocks": str(sol_dense_blocks),
    }

    patched = model_patcher.clone()
    diff_model = patched.model.diffusion_model
    cls_name = type(diff_model).__name__
    mod_name = type(diff_model).__module__

    is_ltx2 = "LTXAV" in cls_name
    is_unet = cls_name == "UNetModel" or "openaimodel" in mod_name
    is_flux = cls_name == "Flux" or ".flux." in mod_name
    is_wan = "WanModel" in cls_name or ".wan." in mod_name
    is_h3 = not (is_ltx2 or is_unet or is_flux or is_wan)
    orig_preprocess = None

    if is_unet:
        engine: Any = DinksterUnetEngine(
            backend=owned_backend,
            checkpoint_path=checkpoint_path,
            animatediff_path=animatediff_path,
            animatediff_config=animatediff_config,
        )
    elif is_flux:
        engine = DinksterFluxEngine(
            backend=owned_backend,
            checkpoint_path=checkpoint_path,
        )
    elif is_wan:
        wan_out_ch = getattr(diff_model, "out_dim", None)
        engine = DinksterWanEngine(
            backend=owned_backend,
            checkpoint_path=checkpoint_path,
            out_channels=int(wan_out_ch) if wan_out_ch is not None else None,
        )
    elif is_ltx2:
        engine = DinksterLtx2Engine(
            backend=owned_backend,
            checkpoint_path=checkpoint_path,
            attn_meta=default_attn_meta,
        )
        orig_preprocess = diff_model.preprocess_text_embeds

        def _rust_ltx2_preprocess(context: Any, unprocessed: bool = False) -> Any:
            if not unprocessed and context.shape[-1] in (
                diff_model.cross_attention_dim + diff_model.audio_cross_attention_dim,
                diff_model.caption_channels * 2,
            ):
                return context
            return engine.preprocess_text(context)

        diff_model.preprocess_text_embeds = _rust_ltx2_preprocess
    else:
        engine = DinksterH3Engine(
            backend=owned_backend,
            checkpoint_path=checkpoint_path,
            lora_path=lora_path,
            lora_strength=lora_strength,
            attn_meta=default_attn_meta,
            extra_vmm_headroom_bytes=extra_vmm_headroom_bytes,
        )
        orig_preprocess = diff_model.preprocess_text_embeds

        def _rust_preprocess_text_embeds(text_states: Any, *args: Any, **kwargs: Any) -> Any:
            if text_states.shape[-1] == diff_model.hidden_size:
                return text_states
            if run_state.get("stock_reason"):
                return orig_preprocess(text_states, *args, **kwargs)
            return engine.refine_text(text_states)

        diff_model.preprocess_text_embeds = _rust_preprocess_text_embeds

    patched._dinkster_runtime_engine = engine
    patched._dinkster_orig_preprocess = orig_preprocess

    supports_unified_hooks = not is_ltx2
    supports_static_lora_merge = hasattr(engine, "set_static_lora_merge")
    supports_gpu_window_plan = is_unet or is_flux or is_wan
    hook_state: dict[str, Any] = {
        "merge_mode": default_lora_merge_mode,
        "merge_entries": [],    # list[(_LoraHookSource, strength)] for static weight merge
        "compiled_merge_sig": None,
        "static_entries": [],   # list[(_LoraHookSource, strength)] for bypass AdapterHookRuntime
        "weight_hooks": [],     # list[(WeightHook, _LoraHookSource)]
        "compiled_sig": None,
        "fused_lane_active": False,
    }

    def _resolve_merge_mode(m_opts: dict[str, Any] | None = None) -> str:
        raw = (
            (m_opts or {}).get("dinkster_lora_merge_mode")
            or default_lora_merge_mode
            or "bypass"
        )
        mode = str(raw).strip()
        if mode not in ("bypass", "on_arrival", "merged_host"):
            raise ValueError(f"Unsupported dinkster_lora_merge_mode={mode!r}")
        return mode if supports_static_lora_merge else "bypass"

    def _extract_split_static_adapters(
        mp: Any, merge_mode: str
    ) -> tuple[list[tuple[_LoraHookSource, float]], list[tuple[_LoraHookSource, float]]]:
        if merge_mode in ("on_arrival", "merged_host"):
            merged = _extract_patcher_static_adapters(
                mp, include_patches=True, include_bypass_injections=False
            )
            bypassed = _extract_patcher_static_adapters(
                mp, include_patches=False, include_bypass_injections=True
            )
            return merged, bypassed
        return [], _extract_patcher_static_adapters(
            mp, include_patches=True, include_bypass_injections=True
        )

    def _sync_compiled_hooks_if_needed() -> None:
        if supports_static_lora_merge:
            m_mode = hook_state["merge_mode"]
            m_specs: list[dict[str, Any]] = []
            m_sig_items: list[tuple[Any, float]] = []
            if m_mode in ("on_arrival", "merged_host"):
                for src, sm in hook_state["merge_entries"]:
                    sp = dict(src.spec)
                    sp["strength_model"] = float(sm)
                    sp["force_bypass"] = False
                    m_specs.append(sp)
                    m_sig_items.append((src.sig_key, float(sm)))
            m_sig = (m_mode if m_specs else "bypass", tuple(m_sig_items))
            if m_sig != hook_state["compiled_merge_sig"]:
                if m_specs:
                    engine.set_static_lora_merge(m_mode, m_specs)
                elif hook_state["compiled_merge_sig"] and hook_state["compiled_merge_sig"][0] != "bypass":
                    engine.clear_static_lora_merge()
                hook_state["compiled_merge_sig"] = m_sig

        if not supports_unified_hooks:
            return
        specs: list[dict[str, Any]] = []
        sig_items: list[tuple[Any, float]] = []
        for src, sm in hook_state["static_entries"]:
            sp = dict(src.spec)
            sp["strength_model"] = float(sm)
            specs.append(sp)
            sig_items.append((src.sig_key, float(sm)))
        for wh, src in hook_state["weight_hooks"]:
            # Base scale is 1.0 in Rust; exact per-step/per-lane `wh.strength_model` is uploaded via `set_explicit_hook_strengths`.
            sp = dict(src.spec)
            sp["strength_model"] = 1.0
            specs.append(sp)
            sig_items.append((src.sig_key, 1.0))
        sig = tuple(sig_items)
        if sig != hook_state["compiled_sig"]:
            if specs:
                engine.attach_adapter_hooks(specs)
            elif hook_state["compiled_sig"]:
                engine.clear_adapter_hooks()
            hook_state["compiled_sig"] = sig

    def _install_patcher_hook_overrides(mp: Any) -> None:
        mp._dinkster_runtime_engine = engine
        if not supports_unified_hooks:
            return

        def _dk_register_all_hook_patches(
            hooks: Any,
            target_dict: dict[str, Any],
            model_options: dict[str, Any] | None = None,
            registered: Any = None,
        ) -> None:
            try:
                import comfy.hooks as c_hooks
            except ImportError:
                import dinkster_inference.hooks as c_hooks

            m_mode = _resolve_merge_mode(model_options if model_options is not None else mp.model_options)
            hook_state["merge_mode"] = m_mode
            m_entries, s_entries = _extract_split_static_adapters(mp, m_mode)
            hook_state["merge_entries"] = m_entries
            hook_state["static_entries"] = s_entries
            wh_list: list[tuple[Any, _LoraHookSource]] = []
            if hooks is not None:
                for hook in hooks.get_type(c_hooks.EnumHookType.Weight):
                    if model_options is not None and registered is not None:
                        if not hook.should_register(mp, model_options, target_dict, registered):
                            continue
                    src = _resolve_weight_hook_source(hook)
                    if src is not None:
                        hook.initialize_timesteps(mp.model)
                        wh_list.append((hook, src))
                        if registered is not None:
                            registered.add(hook)
            hook_state["weight_hooks"] = wh_list
            _sync_compiled_hooks_if_needed()

        def _dk_prepare_hook_patches_current_keyframe(
            t: Any,
            hook_group: Any,
            model_options: dict[str, Any] | None = None,
        ) -> None:
            if hook_group is None:
                return
            curr_t = float(t[0].item() if hasattr(t[0], "item") else t[0])
            t_opts = model_options.get("transformer_options", {}) if model_options else {}
            for hook in hook_group.hooks:
                hook.hook_keyframe.prepare_current_keyframe(curr_t=curr_t, transformer_options=t_opts)

        def _dk_apply_hooks(hooks: Any, force_apply: bool = False) -> dict[str, Any]:
            try:
                import comfy.hooks as c_hooks
            except ImportError:
                import dinkster_inference.hooks as c_hooks

            if not hook_state["fused_lane_active"] and hook_state["compiled_sig"]:
                strengths: list[float] = [float(sm) for (_, sm) in hook_state["static_entries"]]
                for wh, _ in hook_state["weight_hooks"]:
                    if hooks is not None and wh in hooks.hooks:
                        strengths.append(float(wh.strength_model))
                    else:
                        strengths.append(0.0)
                engine.set_explicit_hook_strengths(strengths, b_lanes=1)
            return c_hooks.create_transformer_options_from_hooks(mp, hooks, {})

        def _dk_unpatch_hooks(whitelist_keys_set: Any = None) -> None:
            if hook_state["compiled_sig"] and hook_state["weight_hooks"]:
                base_only = [float(sm) for (_, sm) in hook_state["static_entries"]] + [
                    0.0 for _ in hook_state["weight_hooks"]
                ]
                engine.set_explicit_hook_strengths(base_only, b_lanes=2)
            return None

        mp.register_all_hook_patches = _dk_register_all_hook_patches
        mp.prepare_hook_patches_current_keyframe = _dk_prepare_hook_patches_current_keyframe
        mp.apply_hooks = _dk_apply_hooks
        mp.unpatch_hooks = _dk_unpatch_hooks

    _install_patcher_hook_overrides(patched)
    if hasattr(pe, "CallbacksMP") and hasattr(pe.CallbacksMP, "ON_CLONE"):
        patched.add_callback_with_key(
            pe.CallbacksMP.ON_CLONE,
            "dinkster_runtime_on_clone",
            lambda _orig, cloned: _install_patcher_hook_overrides(cloned),
        )

    run_state: dict[str, Any] = {"seq": 0, "single_cond_pair": False, "uniform_frame_ctx": False}

    def _calc_cond_batch_counting_engine_memory(
        executor: Any,
        model_base: Any,
        conds: list[Any],
        x_in: Any,
        timestep: Any,
        model_options: dict[str, Any],
    ) -> Any:
        """Counts the device memory the engine's weights hold as free when ComfyUI decides
        whether the conds of a step run in one call.

        ComfyUI splits a step into one call per cond when its estimate of activation memory
        exceeds free memory. The engine's weights give way to its workspace, as the weights
        of ComfyUI's own dynamic loader do, which it counts the same way; and a split makes
        streamed weights cross to the device once per cond."""
        patcher = model_base.current_patcher
        held = int(getattr(engine, "mapped_vmm_bytes", 0))
        patcher.get_free_memory = lambda device: mm.get_free_memory(device) + held
        try:
            return executor(model_base, conds, x_in, timestep, model_options)
        finally:
            del patcher.get_free_memory

    def _calc_cond_batch_fused_lanes_wrapper(
        executor: Any,
        model_base: Any,
        conds: list[Any],
        x_in: Any,
        timestep: Any,
        model_options: dict[str, Any],
    ) -> Any:
        """Fuses `[cond, uncond]` into a SINGLE `B=2` GPU forward pass with per-lane `AdapterHookRuntime`
        scales (`[b_lanes=2, num_adapters]`) whenever positive & negative differ ONLY by `WeightHook`s!"""
        if (
            not (is_unet or is_flux or is_wan)
            or not hook_state["weight_hooks"]
            or "multigpu_clones" in model_options
            or len(conds) != 2
            or not conds[0]
            or not conds[1]
            or len(conds[0]) != 1
            or len(conds[1]) != 1
        ):
            return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)

        c0, c1 = conds[0][0], conds[1][0]
        if "default" in c0 or "default" in c1:
            return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)

        try:
            import comfy.hooks as c_hooks
            import comfy.samplers as c_samp
        except ImportError:
            import dinkster_inference.hooks as c_hooks
            import dinkster_inference.samplers as c_samp

        p0 = c_samp.get_area_and_mult(c0, x_in, timestep)
        p1 = c_samp.get_area_and_mult(c1, x_in, timestep)
        if p0 is None or p1 is None or p0.hooks == p1.hooks:
            return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)
        import torch

        if (
            p0.area is not None
            or p1.area is not None
            or p0.control is not None
            or p1.control is not None
            or p0.patches is not None
            or p1.patches is not None
            or torch.is_tensor(p0.mult)
            or torch.is_tensor(p1.mult)
        ):
            return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)
        # Ensure no non-Weight hooks (`TransformerOptionsHook`) differ between lanes
        for hg in (p0.hooks, p1.hooks):
            if hg is not None and hg.get_type(c_hooks.EnumHookType.TransformerOptions):
                return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)

        p0_no_hook = p0._replace(hooks=None)
        p1_no_hook = p1._replace(hooks=None)
        if not c_samp.can_concat_cond(p0_no_hook, p1_no_hook):
            return _calc_cond_batch_counting_engine_memory(executor, model_base, conds, x_in, timestep, model_options)

        mp_cur = getattr(model_base, "current_patcher", patched)
        if p0.hooks is not None:
            mp_cur.prepare_hook_patches_current_keyframe(timestep, p0.hooks, model_options)
        if p1.hooks is not None:
            mp_cur.prepare_hook_patches_current_keyframe(timestep, p1.hooks, model_options)
        if hasattr(mp_cur, "prepare_state"):
            mp_cur.prepare_state(timestep, model_options)

        n_static = len(hook_state["static_entries"])
        n_wh = len(hook_state["weight_hooks"])
        n_tot = n_static + n_wh
        base_ones = [1.0] * n_tot
        lane_mults: list[float] = []
        for p_lane in (p0, p1):
            for _, sm in hook_state["static_entries"]:
                lane_mults.append(float(sm))
            for wh, _ in hook_state["weight_hooks"]:
                if p_lane.hooks is not None and wh in p_lane.hooks.hooks:
                    lane_mults.append(float(wh.strength_model))
                else:
                    lane_mults.append(0.0)
        engine.set_explicit_hook_strengths(base_ones, b_lanes=2, lane_mult_overrides=lane_mults)

        input_x = torch.cat([p0.input_x, p1.input_x])
        c_cat = c_samp.cond_cat([p0.conditioning, p1.conditioning])
        timestep_2 = torch.cat([timestep, timestep])
        t_opts = dict(model_options.get("transformer_options", {}))
        t_opts["cond_or_uncond"] = [0, 1]
        t_opts["uuids"] = [p0.uuid, p1.uuid]
        t_opts["sigmas"] = timestep
        c_cat["transformer_options"] = t_opts

        hook_state["fused_lane_active"] = True
        try:
            if "model_function_wrapper" in model_options:
                out_chunks = model_options["model_function_wrapper"](
                    model_base.apply_model,
                    {"input": input_x, "timestep": timestep_2, "c": c_cat, "cond_or_uncond": [0, 1]},
                ).chunk(2)
            else:
                out_chunks = model_base.apply_model(input_x, timestep_2, **c_cat).chunk(2)
        finally:
            hook_state["fused_lane_active"] = False

        return [out_chunks[0], out_chunks[1]]

    def _park_engine_for_stock_model(device: Any) -> None:
        """The engine computes nothing while the stock model runs, so it holds no device memory
        beside it, and ComfyUI's loader is made to see the memory that frees."""
        # A parked engine is asked too: an earlier park may have left weights on the device.
        if hasattr(engine, "park_to_host") and engine.park_to_host() > 0:
            _aimdo_read_free_memory_again(device)

    def _stock_forward(executor: Any, *args: Any, **kwargs: Any) -> Any:
        """Runs a call the engine does not take on ComfyUI's own model.

        Sampling was prepared for the engine, which leaves the stock model's weights unloaded,
        so the first such call of a run loads them the way ComfyUI does; the engine gives up
        all its device memory to it.
        """
        patcher = run_state.get("patcher")
        if patcher is not None and not run_state.get("stock_loaded"):
            _park_engine_for_stock_model(patcher.load_device)
            mm.load_models_gpu([patcher])
            run_state["stock_loaded"] = True
        return executor(*args, **kwargs)

    def _prepare_sampling_wrapper(
        executor: Any,
        model: Any,
        noise_shape: Any,
        conds: Any,
        model_options: dict[str, Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        m_opts = model_options if model_options is not None else model.model_options
        run_state["patcher"] = model
        run_state["stock_loaded"] = False
        run_state["stock_reason"] = None
        m_mode = _resolve_merge_mode(m_opts)
        if is_h3:
            refiner_archive, unsupported = _classify_h3_static_patches(
                model,
                merge_static_patches=(m_mode in ("on_arrival", "merged_host")),
            )
            if unsupported:
                run_state["stock_reason"] = unsupported
                logging.warning(
                    "dinkster-runtime: ComfyUI's own MiniMax H3 model runs this sampling, because the engine "
                    "cannot apply %d patch(es): %s%s",
                    len(unsupported),
                    "; ".join(unsupported[:8]),
                    " ..." if len(unsupported) > 8 else "",
                )
            engine.set_refiner_lora(refiner_archive)
        # A per-block patch on the stock model, or a ControlNet on a model whose engine takes no
        # residuals, means the stock model computes every call: ComfyUI prepares it as usual
        # and the engine holds no device memory beside it.
        t_opts_prep = m_opts.get("transformer_options", {})
        has_control = (is_unet or is_flux) and isinstance(conds, dict) and any(
            isinstance(c_item, dict) and c_item.get("control") is not None
            for cond_list in conds.values()
            if isinstance(cond_list, (list, tuple))
            for c_item in cond_list
        )
        if t_opts_prep.get("patches_replace", {}).get("dit") or has_control or run_state["stock_reason"]:
            run_state["stock_loaded"] = True
            if has_control or run_state["stock_reason"]:
                _park_engine_for_stock_model(model.load_device)
            return executor(model, noise_shape, conds, model_options=model_options, *args, **kwargs)

        # Ensure static `LoraLoader` / `LoraLoaderBypass` patches are compiled even if no per-cond `WeightHook` was present!
        if supports_unified_hooks and not hook_state["weight_hooks"]:
            m_entries, static_ad = _extract_split_static_adapters(model, m_mode)
            if (
                m_mode != hook_state["merge_mode"]
                or m_entries != hook_state["merge_entries"]
                or static_ad != hook_state["static_entries"]
            ):
                hook_state["merge_mode"] = m_mode
                hook_state["merge_entries"] = m_entries
                hook_state["static_entries"] = static_ad
                _sync_compiled_hooks_if_needed()
                if static_ad:
                    engine.set_explicit_hook_strengths([float(sm) for (_, sm) in static_ad], b_lanes=2)

        # Track run sequence & single-cond-pair status for zero-sync static K_ctx/V_ctx hoisting on UNet & Wan!
        run_state["seq"] = _next_run_seq()
        if isinstance(conds, dict):
            run_state["single_cond_pair"] = all(
                len(v) <= 1 for v in conds.values() if isinstance(v, (list, tuple))
            )
            uniform_ctx = True
            for cond_list in conds.values():
                if not isinstance(cond_list, (list, tuple)):
                    continue
                for c_item in cond_list:
                    if not isinstance(c_item, dict):
                        continue
                    ca_t = c_item.get("cross_attn")
                    if ca_t is None and "model_conds" in c_item:
                        mc_ca = c_item["model_conds"].get("c_crossattn")
                        if mc_ca is not None:
                            ca_t = getattr(mc_ca, "cond", None)
                    if ca_t is not None and hasattr(ca_t, "shape") and len(ca_t.shape) >= 3 and int(ca_t.shape[0]) > 1:
                        uniform_ctx = False
            run_state["uniform_frame_ctx"] = uniform_ctx
        else:
            run_state["single_cond_pair"] = False
            run_state["uniform_frame_ctx"] = False

        if is_unet:
            engine.reset_step_state()

        # Configure GPU-native `CompositeWindowPlan` on `UNet`/`Flux`/`Wan`, or Window-Fused streaming on `MiniMax H3`.
        ctx_h = m_opts.get("context_handler")
        spatial_win = m_opts.get("_dinkster_spatial_window") or model.model_options.get("_dinkster_spatial_window")
        if supports_gpu_window_plan:
            plan_spec: dict[str, Any] = {}
            if spatial_win:
                plan_spec.update(spatial_win)
            inner_ch = ctx_h._inner if isinstance(ctx_h, _RustGpuNativeWindowContextHandler) else ctx_h
            can_fuse_gpu_temporal = (
                inner_ch is not None
                and hasattr(inner_ch, "context_length")
                and int(getattr(inner_ch, "sequential_steps", 0)) == 0
                and not getattr(inner_ch, "split_conds_to_windows", False)
                and not getattr(inner_ch, "cond_retain_index_list", None)
                and not getattr(inner_ch, "latent_retain_index_list", None)
                and (is_wan or is_unet)
            )
            if can_fuse_gpu_temporal:
                plan_spec["temporal"] = {
                    "schedule": str(inner_ch.context_schedule.name),
                    "fuse_method": str(inner_ch.fuse_method.name),
                    "context_length": int(inner_ch.context_length),
                    "context_overlap": int(inner_ch.context_overlap),
                    "context_stride": int(inner_ch.context_stride),
                    "closed_loop": bool(inner_ch.closed_loop),
                    "causal_window_fix": bool(getattr(inner_ch, "causal_window_fix", False)),
                }
                if not isinstance(ctx_h, _RustGpuNativeWindowContextHandler):
                    m_opts["context_handler"] = _RustGpuNativeWindowContextHandler(inner_ch)
            if plan_spec:
                engine.set_window_plan(plan_spec)
            else:
                engine.clear_window_plan()
        elif (
            not is_ltx2
            and ctx_h is not None
            and not isinstance(ctx_h, _RustWindowFusedContextHandler)
        ):
            ctx_h._step = 0
            m_opts["context_handler"] = _RustWindowFusedContextHandler(ctx_h)

        # Ask ComfyUI for the device memory the engine does not hold yet, and no more: with room
        # on the card the text encoder, upsampler and VAEs stay loaded for the next prompt, and
        # when memory is short they are unloaded as before.
        residency = _comfy_engine_residency(mm, engine, model.load_device, model.offload_device)
        engine_wants = max(os.path.getsize(checkpoint_path) - residency.model.loaded_size(), 0) + (2 << 30)
        # An engine that has not loaded yet reads its checkpoint after the models unloaded here
        # have gone to the host. Told of it now, the runtime keeps host copies of those models
        # only while they fit beside the checkpoint.
        if getattr(engine, "_handle", True) is None and hasattr(_get_ffi(), "dk_host_ram_pool_announce_load_bytes"):
            _get_ffi().dk_host_ram_pool_announce_load_bytes(os.path.getsize(checkpoint_path))
        mm.free_memory(engine_wants, model.load_device, keep_loaded=[residency])
        # Memory torch cached for the previous node or prompt's decode is of no use while the
        # engine runs, and keeping it cached under WDDM steals physical device memory from the
        # engine's resident weights.
        mm.soft_empty_cache()
        logging.info(
            "dinkster-runtime before sampling: device free %.0f MiB, backend holds %.0f MiB, engine parked=%s, ComfyUI models loaded=%s",
            mm.get_free_memory(model.load_device) / 2**20,
            engine.backend.allocated_vmm_bytes / 2**20,
            getattr(engine, "is_parked", None),
            [type(m.model.model).__name__ for m in mm.current_loaded_models if m.model is not None],
        )
        if hasattr(model, "match_multigpu_clones"):
            model.match_multigpu_clones()
        if hasattr(sh, "preprocess_multigpu_conds"):
            sh.preprocess_multigpu_conds(conds, model, m_opts)
        aux_models, inf_mem = sh.get_additional_models(conds, model.model_dtype())
        aux_models += sh.get_additional_models_from_model_options(m_opts)
        if hasattr(model, "get_nested_additional_models"):
            aux_models += model.get_nested_additional_models()
        if aux_models:
            mm.load_models_gpu(aux_models, memory_required=inf_mem)

        # Apply any lightweight non-`diffusion_model` `object_patches` (e.g., `model_sampling` from
        # `ModelSamplingFlux`, `ModelSamplingDiscrete`, `AnimateDiff` `beta_schedule`, etc.) onto `model.model`
        # without loading the PyTorch `diffusion_model` weights onto GPU!
        for k_patch, v_patch in getattr(model, "object_patches", {}).items():
            if not str(k_patch).startswith("diffusion_model"):
                parts = str(k_patch).split(".")
                target_obj = model.model
                for p_seg in parts[:-1]:
                    target_obj = getattr(target_obj, p_seg)
                setattr(target_obj, parts[-1], v_patch)

        if is_unet or is_flux or is_wan:
            engine._ensure_loaded()
            return model.model, conds, aux_models

        # Run the text connector or refiner before loading DiT blocks to reduce peak device memory.
        if isinstance(conds, dict):
            for cond_list in conds.values():
                if not isinstance(cond_list, (list, tuple)):
                    continue
                for c_item in cond_list:
                    if not isinstance(c_item, dict):
                        continue
                    ca_t = c_item.get("cross_attn")
                    if ca_t is None and "model_conds" in c_item:
                        mc_ca = c_item["model_conds"].get("c_crossattn")
                        if mc_ca is not None:
                            ca_t = getattr(mc_ca, "cond", None)
                    if ca_t is None or not hasattr(ca_t, "shape"):
                        continue
                    if is_ltx2:
                        unproc = bool(c_item.get("unprocessed_ltxav_embeds", False))
                        if unproc or ca_t.shape[-1] not in (
                            diff_model.cross_attention_dim + diff_model.audio_cross_attention_dim,
                            diff_model.caption_channels * 2,
                        ):
                            engine.preprocess_text(ca_t)
                    else:
                        if ca_t.shape[-1] != diff_model.hidden_size:
                            engine.refine_text(ca_t)

        if owned_backend.budget_gib >= (12.0 if is_ltx2 else 26.0):
            raw_shapes = getattr(noise_shape, "tensors", None)
            if raw_shapes is not None and len(raw_shapes) >= 1:
                s0 = raw_shapes[0]
                v_sh = tuple(s0.shape) if hasattr(s0, "shape") else tuple(s0)
                s1 = raw_shapes[1] if len(raw_shapes) > 1 else None
                a_sh = (tuple(s1.shape) if hasattr(s1, "shape") else tuple(s1)) if s1 is not None else ()
            elif isinstance(noise_shape, (tuple, list)):
                v_sh = tuple(noise_shape)
                a_sh = ()
            else:
                v_sh = ()
                a_sh = ()

            if is_ltx2:
                v_tok = int(v_sh[2] * v_sh[3] * v_sh[4]) if len(v_sh) >= 5 else 4320
                a_tok = int(a_sh[2]) if len(a_sh) >= 3 else 128
                engine._ensure_loaded(req_v_tok=v_tok, req_a_tok=a_tok, req_ctx_tok=1024)
            else:
                vt = int(v_sh[2]) if len(v_sh) >= 5 else 31
                oh = int(v_sh[3]) if len(v_sh) >= 5 else 45
                ow = int(v_sh[4]) if len(v_sh) >= 5 else 80
                at = int(a_sh[-1]) if len(a_sh) >= 1 else 250
                cur_ch = m_opts.get("context_handler")
                eff_t = min(vt, int(getattr(cur_ch, "context_length", vt)) + 1)
                est_s = ((eff_t * ((oh + 1) // 2) * ((ow + 1) // 2) + at + 8192 + 127) // 128) * 128
                engine._ensure_loaded(
                    req_s_len=est_s,
                    req_embed_rows=est_s,
                    req_t_slots=12,
                )

        return model.model, conds, aux_models

    def _unet_diffusion_model_wrapper(
        executor: Any,
        x: Any,
        timesteps: Any = None,
        context: Any = None,
        y: Any = None,
        control: Any = None,
        transformer_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        t_opts = transformer_options if transformer_options is not None else {}
        if control is not None or t_opts.get("patches") or t_opts.get("patches_replace"):
            return _stock_forward(executor, x, timesteps, context, y, control, t_opts, **kwargs)
        cou = tuple(int(v) for v in (t_opts.get("cond_or_uncond") or ()))
        # Uniform lanes can share one text embedding across frames and windows.
        if (
            run_state["single_cond_pair"]
            and run_state["uniform_frame_ctx"]
            and context is not None
            and context.ndim == 3
            and x.shape[0] == context.shape[0]
        ):
            n_lanes = len(cou)
            if n_lanes == 2 and context.shape[0] > 2 and context.shape[0] % 2 == 0:
                context = context[:: context.shape[0] // 2]
            elif n_lanes == 1 and context.shape[0] > 1:
                context = context[:1]
        b_ctx = 1 if context.ndim == 2 else int(context.shape[0])
        l_ctx = int(context.shape[-2])
        fp = (
            _make_ctx_fp(int(run_state["seq"]), cou, b_ctx, l_ctx)
            if run_state["single_cond_pair"] and len(cou) > 0
            else 0
        )
        return engine.forward(x, timesteps, context, y=y, ctx_fp=fp)

    def _flux_diffusion_model_wrapper(
        executor: Any,
        x: Any,
        timestep: Any,
        context: Any,
        y: Any = None,
        guidance: Any = None,
        ref_latents: Any = None,
        control: Any = None,
        transformer_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        t_opts = transformer_options if transformer_options is not None else {}
        if (
            ref_latents is not None
            or control is not None
            or t_opts.get("patches")
            or t_opts.get("patches_replace")
            or kwargs.get("attention_mask") is not None
        ):
            return _stock_forward(executor, x, timestep, context, y, guidance, ref_latents, control, t_opts, **kwargs)
        return engine.forward(x, timestep, context, y=y, guidance=guidance)

    def _wan_diffusion_model_wrapper(
        executor: Any,
        x: Any,
        timestep: Any,
        context: Any,
        clip_fea: Any = None,
        time_dim_concat: Any = None,
        transformer_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        t_opts = transformer_options if transformer_options is not None else {}
        if (
            time_dim_concat is not None
            or "reference_latent" in kwargs
            or t_opts.get("patches")
            or t_opts.get("patches_replace")
        ):
            return _stock_forward(executor, x, timestep, context, clip_fea, time_dim_concat, t_opts, **kwargs)
        cou = tuple(int(v) for v in (t_opts.get("cond_or_uncond") or ()))
        b_ctx = 1 if context.ndim == 2 else int(context.shape[0])
        l_ctx = int(context.shape[-2])
        fp = (
            _make_ctx_fp(int(run_state["seq"]), cou, b_ctx, l_ctx)
            if run_state["single_cond_pair"] and len(cou) > 0
            else 0
        )
        return engine.forward(x, timestep, context, clip_fea=clip_fea, ctx_fp=fp)

    def _diffusion_model_wrapper(
        executor: Any,
        x: Any,
        timestep: Any,
        context: Any,
        transformer_options: dict[str, Any] | None = None,
        minimax_payload: dict[str, Any] | None = None,
        denoise_mask: Any = None,
        audio_denoise_mask: Any = None,
        **kwargs: Any,
    ) -> Any:
        t_opts = transformer_options if transformer_options is not None else {}
        if t_opts.get("patches_replace", {}).get("dit") or run_state.get("stock_reason"):
            return _stock_forward(
                executor,
                x,
                timestep,
                context,
                t_opts,
                minimax_payload=minimax_payload,
                denoise_mask=denoise_mask,
                audio_denoise_mask=audio_denoise_mask,
                **kwargs,
            )

        sample_sigs = t_opts.get("sample_sigmas")
        if sample_sigs is not None and hasattr(sample_sigs, "detach"):
            raw_s = [float(v) for v in sample_sigs.detach().cpu().reshape(-1).tolist() if float(v) > 0.0]
            # `sample_sigmas` is in `[0..1]` or `[0..1000]`. The key is the schedule alone, so
            # the engine is asked once per sampling run and not once per step.
            norm_s = [v / 1000.0 if v > 1.5 else v for v in raw_s]
            sig_key = tuple(round(v, 6) for v in norm_s)
            if run_state.get("last_h3_prehoist") != sig_key:
                run_state["last_h3_prehoist"] = sig_key
                engine.prehoist_sigmas(norm_s)

        win_pair = t_opts.get("_dinkster_window_meta")
        if win_pair is not None:
            win_meta, step_idx = win_pair
        else:
            win_meta, step_idx = None, 0

        attn_meta = _extract_attn_meta(default_attn_meta, t_opts)
        audio = x[1] if len(x) > 1 else None
        batch = int(x[0].shape[0])

        def _h3_lane(i: int) -> Any:
            return engine.forward_velocity(
                video_x=_batch_lane(x[0], i, batch),
                audio_x=_batch_lane(audio, i, batch),
                context_bf16=_batch_lane(context, i, batch),
                sigma=float(_batch_lane(timestep, i, batch).flatten()[0].item()) / 1000.0,
                step_idx=step_idx,
                payload=minimax_payload,
                denoise_mask=_batch_lane(denoise_mask, i, batch),
                audio_denoise_mask=_batch_lane(audio_denoise_mask, i, batch),
                attn_meta=attn_meta,
                window_meta=win_meta,
            )

        return _run_batch_lanes(batch, _h3_lane)

    def _ltx2_diffusion_model_wrapper(
        executor: Any,
        x: Any,
        timestep: Any,
        context: Any,
        attention_mask: Any = None,
        frame_rate: float = 25.0,
        transformer_options: dict[str, Any] | None = None,
        keyframe_idxs: Any = None,
        denoise_mask: Any = None,
        **kwargs: Any,
    ) -> Any:
        t_opts = transformer_options if transformer_options is not None else {}
        if (
            t_opts.get("patches_replace", {}).get("dit")
            or keyframe_idxs is not None
            or denoise_mask is not None
            or kwargs.get("ref_audio") is not None
        ):
            return _stock_forward(
                executor,
                x,
                timestep,
                context,
                attention_mask,
                frame_rate,
                t_opts,
                keyframe_idxs,
                denoise_mask=denoise_mask,
                **kwargs,
            )
        if isinstance(timestep, (list, tuple)):
            v_ts_t = timestep[0]
            a_ts_t = timestep[1] if len(timestep) > 1 else timestep[0]
        else:
            v_ts_t = timestep
            a_ts_t = kwargs.get("a_timestep", timestep)
        attn_meta = _extract_attn_meta(default_attn_meta, t_opts)
        vx = x[0] if isinstance(x, (list, tuple)) else x
        ax = x[1] if isinstance(x, (list, tuple)) and len(x) > 1 else None
        batch = int(vx.shape[0])

        def _ltx2_lane(i: int) -> Any:
            v_sigma = float(_batch_lane(v_ts_t, i, batch).flatten()[0].item())
            a_lane = _batch_lane(a_ts_t, i, batch)
            return engine.forward_velocity(
                video_x=_batch_lane(vx, i, batch),
                audio_x=_batch_lane(ax, i, batch),
                context_bf16=_batch_lane(context, i, batch),
                v_sigma=v_sigma,
                a_sigma=float(a_lane.flatten()[0].item()) if a_lane is not None else v_sigma,
                frame_rate=float(frame_rate),
                attn_meta=attn_meta,
            )

        import torch

        if batch > 1 and torch.is_tensor(context) and torch.is_tensor(v_ts_t):
            v_sig = [float(_batch_lane(v_ts_t, i, batch).flatten()[0].item()) for i in range(batch)]
            a_sig = [
                float(_batch_lane(a_ts_t, i, batch).flatten()[0].item()) if a_ts_t is not None else v_sig[i]
                for i in range(batch)
            ]
            if len(set(v_sig)) == 1 and len(set(a_sig)) == 1:
                out = engine.forward_velocity_lanes(
                    video_x=vx,
                    audio_x=ax,
                    context_bf16=context,
                    v_sigma=v_sig[0],
                    a_sigma=a_sig[0],
                    frame_rate=float(frame_rate),
                    attn_meta=attn_meta,
                )
                if out is not None:
                    return out
        return _run_batch_lanes(batch, _ltx2_lane)

    if is_ltx2:
        def _ltx2_outer_sample_wrapper(
            executor: Any,
            noise: Any,
            latent_image: Any,
            sampler: Any,
            sigmas: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if sigmas is not None and hasattr(sigmas, "detach"):
                s_list = [float(x) for x in sigmas.detach().cpu().reshape(-1).tolist() if float(x) > 0.0]
                engine.prehoist_sigmas(s_list)
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)

        patched.add_wrapper_with_key(
            pe.WrappersMP.OUTER_SAMPLE,
            "dinkster_runtime_outer_sample",
            _ltx2_outer_sample_wrapper,
        )

    if is_unet:
        diff_wrapper: Any = _unet_diffusion_model_wrapper
    elif is_flux:
        diff_wrapper = _flux_diffusion_model_wrapper
    elif is_wan:
        diff_wrapper = _wan_diffusion_model_wrapper
    elif is_ltx2:
        diff_wrapper = _ltx2_diffusion_model_wrapper
    else:
        diff_wrapper = _diffusion_model_wrapper

    patched.add_wrapper_with_key(
        pe.WrappersMP.PREPARE_SAMPLING,
        "dinkster_runtime_prepare_sampling",
        _prepare_sampling_wrapper,
    )
    if is_unet or is_flux or is_wan:
        patched.add_wrapper_with_key(
            pe.WrappersMP.CALC_COND_BATCH,
            "dinkster_runtime_calc_cond_batch",
            _calc_cond_batch_fused_lanes_wrapper,
        )
    else:

        def _calc_cond_batch_keep_lanes_wrapper(
            executor: Any,
            model_base: Any,
            conds: list[Any],
            x_in: Any,
            timestep: Any,
            model_options: dict[str, Any],
        ) -> Any:
            """Keeps the conds of one step in one call when device memory is short.

            ComfyUI splits a step into one call per cond when its estimate of the torch model's
            activation memory exceeds free memory. The engine's activations live in its own
            workspace, and a split makes streamed weights cross to the device once per cond,
            so the estimate is taken out of the decision for the length of the call."""
            patcher = model_base.current_patcher
            patcher.get_free_memory = lambda device: float(1 << 50)
            try:
                return executor(model_base, conds, x_in, timestep, model_options)
            finally:
                del patcher.get_free_memory

        patched.add_wrapper_with_key(
            pe.WrappersMP.CALC_COND_BATCH,
            "dinkster_runtime_calc_cond_batch",
            _calc_cond_batch_keep_lanes_wrapper,
        )
    patched.add_wrapper_with_key(
        pe.WrappersMP.DIFFUSION_MODEL,
        "dinkster_runtime_diffusion_model",
        diff_wrapper,
    )
    return patched, engine


def load_dinkster_model(
    checkpoint_path: str | Path,
    *,
    lora_path: str | Path | None = None,
    lora_strength: float = 1.0,
    budget_gib: float | None = None,
    backend: DinksterBackend | None = None,
    attn_mode: str = "ck_int8",
    sol_tau: float = 1.0,
    sol_topk: float = 0.0,
    sol_dense_blocks: str = "0,1",
    sol_start: float = 0.0,
    sol_end: float = 1.0,
    extra_vmm_headroom_bytes: int = 0,
    animatediff_path: str | Path | None = None,
    animatediff_config: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Zero-double-read ComfyUI / `dinkster-inference` `ModelPatcher` loader for `dinkster-runtime`.

    Reads only the `.safetensors` JSON header (or safe CPU metadata for `.ckpt`/`.pt`) to instantiate
    the lightweight `BaseModel` shell (`model_sampling`, `latent_format`, `extra_conds`) on `torch.device("meta")`
    in ~10-30 ms with 0 bytes of PyTorch GPU allocation, then routes `diffusion_model` to `dinkster-runtime`!
    """
    import struct
    import torch

    ckpt_p = Path(checkpoint_path)
    try:
        import comfy.model_detection as md
        import comfy.model_management as mm
        import comfy.model_patcher as mp_mod
        import comfy.utils as c_utils
    except ImportError:
        import dinkster_inference.model_detection as md
        import dinkster_inference.model_management as mm
        import dinkster_inference.model_patcher as mp_mod
        import dinkster_inference.utils as c_utils

    dt_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }

    if ckpt_p.suffix.lower() == ".safetensors":
        with ckpt_p.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        meta = hdr.pop("__metadata__", {})
        sd = {
            k: torch.empty(v["shape"], dtype=dt_map.get(v["dtype"], torch.bfloat16), device="meta")
            for k, v in hdr.items()
        }
    else:
        raw_sd = c_utils.load_torch_file(str(ckpt_p), safe_load=True)
        meta = {}
        sd = {
            k: torch.empty(v.shape, dtype=v.dtype, device="meta")
            for k, v in raw_sd.items()
            if isinstance(v, torch.Tensor)
        }
        del raw_sd

    pfx = md.unet_prefix_from_state_dict(sd)
    mc = md.model_config_from_unet(sd, pfx, metadata=meta)
    if mc is None:
        pfx = ""
        mc = md.model_config_from_unet(sd, pfx, metadata=meta)
    if mc is None:
        raise RuntimeError(f"load_dinkster_model: failed to detect model config for {ckpt_p}")

    load_dev = mm.get_torch_device()
    offload_dev = mm.unet_offload_device()
    try:
        mc.set_inference_dtype(torch.bfloat16, torch.bfloat16, device=load_dev)
    except TypeError:
        mc.set_inference_dtype(torch.bfloat16, torch.bfloat16)

    model = mc.get_model(sd, pfx, device=torch.device("meta"))
    shell_mp = mp_mod.ModelPatcher(model, load_device=load_dev, offload_device=offload_dev)
    return patch_dinkster_model(
        shell_mp,
        ckpt_p,
        lora_path=lora_path,
        lora_strength=lora_strength,
        budget_gib=budget_gib,
        backend=backend,
        attn_mode=attn_mode,
        sol_tau=sol_tau,
        sol_topk=sol_topk,
        sol_dense_blocks=sol_dense_blocks,
        sol_start=sol_start,
        sol_end=sol_end,
        extra_vmm_headroom_bytes=extra_vmm_headroom_bytes,
        animatediff_path=animatediff_path,
        animatediff_config=animatediff_config,
    )


def cuda_visible_device_count() -> int:
    """Returns the number of visible CUDA GPUs discovered by `dinkster-hal`."""
    return int(_get_ffi().dk_cuda_visible_device_count())


class DinksterMultiGpuLlmEngine:
    """Multi-GPU LLM / VLM Engine supporting `tp` (Tensor Parallel) and `pp` (Pipeline Parallel)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        num_gpus: int = 2,
        per_gpu_budget_gib: float = 24.0,
        mode: str = "tp",
        max_seq_len: int = 2048,
        max_prefill_len: int = 1024,
    ) -> None:
        self._lib = _get_ffi()
        self.num_gpus = int(num_gpus)
        self.mode = str(mode)
        budget_b = int(float(per_gpu_budget_gib) * (1024**3))
        self._handle = self._lib.dk_mgpu_llm_engine_create(
            self.num_gpus,
            budget_b,
            self.mode.encode("utf-8"),
            str(checkpoint_path).encode("utf-8"),
            int(max_seq_len),
            int(max_prefill_len),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_mgpu_llm_engine_create")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_mgpu_llm_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        p_arr = (ctypes.c_int32 * len(prompt_ids))(*[int(t) for t in prompt_ids])
        out_arr = (ctypes.c_int32 * int(max_new_tokens))()
        out_n = ctypes.c_size_t(0)
        metrics = (ctypes.c_double * 6)()
        rc = self._lib.dk_mgpu_llm_generate(
            self._handle,
            p_arr,
            len(prompt_ids),
            int(max_new_tokens),
            1 if do_sample else 0,
            float(temperature),
            int(top_k),
            float(top_p),
            ctypes.c_uint64(int(seed)),
            out_arr,
            ctypes.byref(out_n),
            metrics,
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_mgpu_llm_generate")
        n = int(out_n.value)
        return {
            "generated_ids": [int(out_arr[i]) for i in range(n)],
            "prefill_ms": float(metrics[0]),
            "decode_ms": float(metrics[1]),
            "total_gen_ms": float(metrics[2]),
            "prefill_tok_per_s": float(metrics[3]),
            "decode_tok_per_s": float(metrics[4]),
            "effective_gb_per_s": float(metrics[5]),
        }


class _AssignedDiffusionEngine:
    _family: str

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        backends: tuple[DinksterBackend, ...] | None = None,
        num_gpus: int | None = None,
        per_gpu_budget_gib: float | None = None,
        _adapters: bytes | None = None,
        _grant: ManagedGrant | None = None,
    ) -> None:
        self._lib = _get_ffi()
        if backends is None:
            count = 2 if num_gpus is None else int(num_gpus)
            budget = 24.0 if per_gpu_budget_gib is None else float(per_gpu_budget_gib)
            backends = tuple(DinksterBackend(budget, i) for i in range(count))
        elif num_gpus is not None or per_gpu_budget_gib is not None:
            raise ValueError("Assigned backends already specify GPU count and budgets")
        self.backends = backends
        self.num_gpus = len(backends)
        handles = (ctypes.c_void_p * self.num_gpus)(*(be._handle for be in backends))
        suffix = "with_adapters" if _adapters is not None else "on_backends"
        name = f"dk_mgpu_{self._family}_engine_create_{suffix}"
        extra = () if _adapters is None else (_adapters,)
        call: tuple[Any, ...] = ()
        if _grant is not None:
            name, call = "dk_managed_h3_sampler_create", (_grant.number,)
        self._handle = getattr(self._lib, name)(
            *call, handles, len(handles), str(checkpoint_path).encode(), *extra
        )
        if not self._handle:
            _raise_last_err(self._lib, name)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            getattr(self._lib, f"dk_mgpu_{self._family}_engine_destroy")(self._handle)
            self._handle = None
            self.backends = ()

    def __del__(self) -> None:
        self.close()


class _MultiGpuDiffusionEngine(_AssignedDiffusionEngine):
    def set_window_plan(self, layers: dict[str, Any]) -> None:
        name = f"dk_mgpu_{self._family}_set_window_plan"
        rc = getattr(self._lib, name)(self._handle, json.dumps(layers).encode("utf-8"))
        if rc != 0:
            _raise_last_err(self._lib, name)


def host_weight_bytes_by_model(models: Sequence[object]) -> list[int]:
    """Count shared checkpoint pages once and private adapter factors per model."""
    groups = []
    indices = []
    for index, model in enumerate(models):
        for group in (getattr(model, "_weight_owners", None), getattr(model, "_vision_owners", None),
                      *getattr(model, "_factor_owners", ())):
            if group:
                groups.append(group)
                indices.append(index)
    if not groups:
        return [0] * len(models)
    owners = (ctypes.c_void_p * len(groups))(*groups)
    sizes = (ctypes.c_size_t * len(groups))()
    _get_ffi().dk_host_weight_bytes_by_group(owners, len(groups), sizes)
    totals = [0] * len(models)
    for index, size in zip(indices, sizes, strict=True):
        totals[index] += size
    return totals


_HOST_DEMAND_FIELDS = (
    "total", "streamed", "largest", "per_rank", "factors", "transient",
    "schedule_total", "schedule_largest",
)


def _host_spec(weights: Sequence[dict[str, Any]], **call: Any) -> bytes:
    return json.dumps({"weights": list(weights), **call}, allow_nan=False, default=os.fspath).encode()


def host_demand(weights: Sequence[dict[str, Any]]) -> dict[str, int]:
    """The host layout the runtime reads from the named weights' checkpoints.

    Each item names a `kind` such as `"minimax_h3.diffusion"`, its checkpoint `path` and
    what that kind needs to know of the call. Nothing is admitted or loaded.
    """
    lib = _get_ffi()
    sizes = (ctypes.c_size_t * len(_HOST_DEMAND_FIELDS))()
    if lib.dk_host_demand(_host_spec(weights), sizes) != 0:
        _raise_last_err(lib, "dk_host_demand")
    return dict(zip(_HOST_DEMAND_FIELDS, sizes, strict=True))


class RankPlan(NamedTuple):
    """The devices a sample runs on and its split. `devices` are their places among the
    devices the sample was offered, in rank order, and `ranks` how many there are.
    `reason` says why the requested split or some offered devices are not used, and is
    empty when they all are. It also says when a head split runs a checkpoint whose FP8
    layers each GPU scales by the tokens it holds, since the output can then differ from
    the one-GPU output. The report a sample makes after a sequence split also says there
    what the split ran for an attention method the sample names."""

    ranks: int
    split: str
    reason: str
    devices: tuple[int, ...]


def sampling_ranks(
    weights: Sequence[dict[str, Any]], budgets: Sequence[int], steps: int, cfg: float,
    shapes: Sequence[Sequence[int]], *,
    windows: dict[str, Any] | None = None, strategy: str = "auto",
    ordinals: Sequence[int] | None = None,
) -> RankPlan:
    """Choose a sample's split and devices before opening a backend or reading sample data.

    `weights` names what the call runs, as for `host_demand`; `budgets` are the bytes each
    offered device may map; `shapes` are the latent stream shapes in the model's order,
    the sampled latent first. `ordinals` are the CUDA ordinals of the offered devices
    when they are not their places in `budgets`; the reason names devices by them.

    The devices chosen are the same whatever order they are offered in: those that are
    granted enough for the whole model, or, when none is, as much as the one granted
    the most. The sampler takes the devices it is granted in their order. Under a grant it
    makes the same choice from the limit the grant assigned each device, so it runs this
    plan's split on this plan's devices also when it is handed a device the plan left out.
    A sampler under no grant takes every device it is handed to hold the model.

    `strategy` is a split's name, `require:` before it to fail when it cannot run, and
    `exact:N:` before that to fail unless N devices run. `sequence`, and `ring` as a
    preference, run only on devices with direct links between them. A required `ring`
    or `ring_fp8` also runs on devices without them: every device then passes keys and
    values through host memory, which is slow, and the reason says so with a warning that
    the sample also logs. Nothing else runs a sequence split without direct links: a
    preference falls back, and a required head split fails. `weights` splits the model's
    blocks over every device that was granted memory, in the order they are offered, and
    takes the relative share of each after a colon, as in `weights:2,1`: one share for
    each device of the split. Required shares run the cut they name, each device ending at
    the block nearest its share, or the sample fails when a device cannot hold its blocks.
    Preferred shares may run a cut the devices' memory moved; the sample's dispatch reason
    then names the cut that ran and the one the shares ask for. A sequence split of a
    sample that names an attention method without a schedule reports again after the
    sample, with this plan's reason and then what its passes ran: the method, or exact
    attention in its place and why.
    """
    lib = _get_ffi()
    chosen: list[tuple[int, str, str]] = []

    def report(ranks: int, split: bytes, reason: bytes) -> bool:
        chosen.append((ranks, split.decode(), reason.decode()))
        return True

    spec = _host_spec(
        weights, budgets=list(budgets), steps=steps, cfg=cfg,
        shapes=[list(shape) for shape in shapes], windows=windows or {}, strategy=strategy,
        ordinals=list(ordinals or ()),
    )
    devices = (ctypes.c_size_t * len(budgets))()
    count = lib.dk_diffusion_sampling_devices(spec, devices, _DISPATCH(report))
    if not count:
        _raise_last_err(lib, "dk_diffusion_sampling_devices")
    return RankPlan(*chosen[0], tuple(devices[:count]))


def text_encoder_ranks(
    weights: Sequence[dict[str, Any]], budgets: Sequence[int], *, strategy: str = "auto",
    ordinals: Sequence[int] | None = None,
) -> RankPlan:
    """Choose a text encoder's layout and devices before opening a backend or reading a
    weight.

    `weights` names what the encoder runs, as for `host_demand`; `budgets` are the bytes
    each offered device may map; `ordinals` are the CUDA ordinals of the offered devices
    when they are not their places in `budgets`, and the reason names devices by them.
    `strategy` is asked in the words of a sampler's: `auto`, `pp` (a pipeline with a
    stage on each device) or `tp` (a tensor parallel rank on each), `require:` before a
    split that must not fall back, and `exact:N:` before either for a device count that
    must be met, so `exact:1:auto` is the whole encoder on one device.

    The plan's `split` is the method to load the encoder with, `single`, `pp` or `tp`,
    and its `devices` are the device of a whole encoder or those of the stages or ranks
    in order. `auto` keeps the encoder whole on a device that holds it and otherwise
    makes a pipeline of the fewest devices that hold it together. A preferred split that
    cannot run falls back to the whole encoder and `reason` says why. A required split
    or an exact count that cannot run raises, and so does a split asked of an encoder
    that has none in the runtime.
    """
    lib = _get_ffi()
    chosen: list[tuple[int, str, str]] = []

    def report(ranks: int, method: bytes, reason: bytes) -> bool:
        chosen.append((ranks, method.decode(), reason.decode()))
        return True

    spec = _host_spec(
        weights, budgets=list(budgets), strategy=strategy, ordinals=list(ordinals or ())
    )
    devices = (ctypes.c_size_t * len(budgets))()
    count = lib.dk_text_encoder_devices(spec, devices, _DISPATCH(report))
    if not count:
        _raise_last_err(lib, "dk_text_encoder_devices")
    return RankPlan(*chosen[0], tuple(devices[:count]))


class _SampleEvents:
    """The callbacks of one sampling call. ctypes cannot propagate an exception across
    the callback boundary: the first one a callback raises stops the call and is kept
    in `error` for the caller to raise."""

    def __init__(
        self, cancelled: Callable[[], bool] | None, progress: Callable[[int, int], None] | None,
        dispatch: Callable[[RankPlan], None] | None,
    ) -> None:
        self.error: BaseException | None = None

        def check_cancelled() -> bool:
            try:
                return cancelled is not None and cancelled()
            except BaseException as exc:
                self.error = exc
                return True

        def report(call: Callable[[], None]) -> bool:
            try:
                call()
                return True
            except BaseException as exc:
                self.error = exc
                return False

        self.cancelled = _CANCEL_PROBE(check_cancelled) if cancelled is not None else _CANCEL_PROBE()
        self.progress = _STEP_PROGRESS() if progress is None else _STEP_PROGRESS(
            lambda step, total: report(lambda: progress(step, total))
        )
        def devices(ranks: int) -> tuple[int, ...]:
            # The ranks that run are the first the sample was handed unless its grant's
            # limits chose others.
            places = (ctypes.c_size_t * ranks)()
            count = _get_ffi().dk_sampling_dispatched_ranks(places, ranks)
            return tuple(places[:count])

        warned = False

        def told(ranks: int, split: bytes, reason: bytes) -> bool:
            nonlocal warned
            plan = RankPlan(ranks, split.decode(), reason.decode(), devices(ranks))
            if "Warning: " in plan.reason and not warned:
                # A sample is warned once of what it was told to run and is slow, such as
                # Ring through host memory, also when nothing reads its dispatch.
                warned = True
                logging.warning("dinkster-runtime: %s on %d GPUs: %s", plan.split, ranks, plan.reason)
            return True if dispatch is None else report(lambda: dispatch(plan))

        self.dispatch = _DISPATCH(told)


class _DiffusionRanks:
    """The ranks of one resident diffusion handle, in the order of its backends."""

    _lib: Any
    _lock: Any
    _handle: int | None
    backends: tuple[DinksterBackend, ...]

    @contextmanager
    def _attention(
        self, schedule: str | None, report: Callable[[str], None] | None
    ) -> Iterator[None]:
        """Scope the selection to a single sample under the resident handle's lock."""
        if schedule is None:
            yield
            return
        messages: list[bytes] = []
        receive = ctypes.CFUNCTYPE(None, ctypes.c_char_p)(messages.append)
        handle = ctypes.c_void_p(self._handle)
        take = self._lib.dk_diffusion_take_attention_report
        if self._lib.dk_diffusion_set_attention(handle, schedule.encode()):
            _raise_last_err(self._lib, "dk_diffusion_set_attention")
        try:
            yield
        finally:
            if take(handle, receive):
                _raise_last_err(self._lib, "dk_diffusion_take_attention_report")
        if report is not None:
            report(messages[0].decode())

    def mapped_bytes_by_rank(self) -> tuple[int, ...]:
        with self._lock:
            if not self._handle:
                return ()
            sizes = (ctypes.c_size_t * len(self.backends))()
            if self._lib.dk_diffusion_mapped_bytes(self._handle, sizes, len(sizes)):
                _raise_last_err(self._lib, "dk_diffusion_mapped_bytes")
            return tuple(sizes)

    def weight_ranges(self) -> tuple[tuple[int, int, int], ...]:
        """The blocks each device ran in the calling thread's last sampling call, when that
        call was on this sampler, returned its sample and ran a `weights` split to its end:
        `(device ordinal, first block, end block)` for each device in stage order. Empty
        when the call ran another way, also when it gave a `weights` split up for one
        device, and when it failed."""
        with self._lock:
            if not self._handle:
                return ()
            capacity = len(self.backends)
            ordinals, starts, ends = ((ctypes.c_size_t * capacity)() for _ in range(3))
            count = self._lib.dk_diffusion_weight_ranges(
                self._handle, ordinals, starts, ends, capacity
            )
            return tuple(zip(ordinals[:count], starts[:count], ends[:count]))

    def park_rank(self, rank: int) -> int:
        with self._lock:
            if not self._handle:
                return 0
            freed = self._lib.dk_diffusion_park_rank(self._handle, rank)
            if freed == ctypes.c_size_t(-1).value:
                _raise_last_err(self._lib, "dk_diffusion_park_rank")
            return freed

    def ensure_backends(
        self, backends: Sequence[DinksterBackend], grant: ManagedGrant | None = None
    ) -> None:
        """Load a replica on each of `backends` the sampler has no rank on, under `grant`
        for a sampler that was loaded with one. Existing ranks keep their places."""
        with self._lock:
            if not self._handle:
                raise ValueError("The sampler is closed")
            for backend in backends:
                if any(loaded is backend for loaded in self.backends):
                    continue
                if grant is not None:
                    name = "dk_managed_diffusion_add_replica"
                    failed = getattr(self._lib, name)(grant.number, self._handle, backend._handle)
                else:
                    name = "dk_diffusion_add_replica"
                    failed = getattr(self._lib, name)(self._handle, backend._handle)
                if failed != 0:
                    _raise_last_err(self._lib, name)
                self.backends += (backend,)
                self._ranks_added()

    def _ranks_added(self) -> None:
        pass

    def _granted_ranks(
        self, granted_devices: int | None, backends: Sequence[DinksterBackend] | None
    ) -> Any:
        """The ranks a sample may run on, as the runtime reads them: the ranks loaded on
        `backends`, in that order, or else the first `granted_devices` ranks, or all."""
        if backends is None:
            count = len(self.backends) if granted_devices is None else granted_devices
            ranks = list(range(count))
        elif granted_devices is not None:
            raise ValueError("Name the sampling devices by their backends or by a count")
        else:
            loaded = {id(backend): rank for rank, backend in enumerate(self.backends)}
            if any(id(backend) not in loaded for backend in backends):
                raise ValueError("The sampler has no rank on one of the sampling backends")
            ranks = [loaded[id(backend)] for backend in backends]
        return (ctypes.c_size_t * len(ranks))(*ranks)


def _weight_groups(models: Sequence[object], vision: bool) -> list[int]:
    groups = [group for model in models if (group := getattr(model, "_weight_owners", None))]
    if vision:
        groups.extend(group for model in models if (group := getattr(model, "_vision_owners", None)))
    return groups


def _factor_groups(models: Sequence[object], ranks: int) -> list[int]:
    return [group for model in models for group in getattr(model, "_factor_owners", ())[:ranks]]


def _owner_array(groups: list[int]) -> tuple[Any, int]:
    return (ctypes.c_void_p * len(groups))(*groups), len(groups)


class HostAdmission:
    """What a call was admitted with: `required`, the host bytes it must be able to
    allocate, and `persistent`, the bytes its weights occupy with nothing on a device."""

    def __init__(self, handle: int, required: int, persistent: int, ranks: int, vision: bool) -> None:
        self._handle: int | None = handle
        self._ranks = ranks
        self._vision = vision
        self.required = required
        self.persistent = persistent

    def loaded(self, model: object) -> None:
        """Say that `model` is loaded for the call. What it holds on the host now is no
        longer counted as bytes the call has yet to allocate, which leaves that room to
        optional host copies."""
        if self._handle is not None:
            groups = _weight_groups((model,), self._vision) + _factor_groups((model,), self._ranks)
            _get_ffi().dk_host_admission_loaded(self._handle, *_owner_array(groups))


@contextmanager
def admit_host(
    weights: Sequence[dict[str, Any]], *, models: Sequence[object] = (),
    factors: Sequence[object] = (), ranks: int = 1, extra: int = 0,
    schedule: tuple[int, str] | None = None, vision: bool = False,
    conditioning: Mapping[str, Any] | None = None,
) -> Iterator[HostAdmission]:
    """Admit the host memory a call requires, for as long as the context is open.

    `weights` names what the call runs, as for `host_demand`; `models` are those of them
    already loaded, whose host copies count toward it (with `vision`, an encoder's vision
    tower too), and `factors` the loaded samplers whose ranks' adapter factors do;
    `ranks` is the number of devices; `extra` is bytes of the caller's own data the call
    copies to the host; `schedule` is the sampler's steps and name when it samples.
    `conditioning` describes what a sampling call is given: its `cfg` and its `positive`
    and `negative` streams, each by the `storage_bytes` it is stored in or the `shape`
    of its tensor, and the `dtype` of its elements (`F32` unless given); and, for a
    MiniMax H3 stream, the rows it passes `tags` for and the values of each of the
    `latents` (frame guides and references) it passes. The runtime works out the copies
    its sampler makes of them, so they are no part of `extra`.

    The runtime works out the admission's figures. Copies the required figure counts on
    stay until the context closes, and no optional host copy takes the admitted room. A
    caller that loads a model inside the context reports it with `loaded`.
    """
    call: dict[str, Any] = {"ranks": ranks, "extra": extra}
    if schedule is not None:
        call["schedule"] = {"steps": schedule[0], "sampler": schedule[1]}
    if conditioning is not None:
        call["conditioning"] = conditioning
    lib = _get_ffi()
    sizes = (ctypes.c_size_t * 2)()
    handle = lib.dk_host_admit(
        _host_spec(weights, **call), *_owner_array(_weight_groups(models, vision)),
        *_owner_array(_factor_groups(factors, ranks)), sizes,
    )
    if not handle:
        _raise_last_err(lib, "dk_host_admit")
    admission = HostAdmission(handle, sizes[0], sizes[1], ranks, vision)
    try:
        yield admission
    finally:
        admission._handle = None
        lib.dk_host_admission_release(handle)


class ManagedGrant:
    """What a call runs under in a worker that manages memory: its host admission (the
    `required` and `persistent` figures of `admit_host`), the weights it declared and the
    devices it was assigned. A load made with `grant=` is refused before a weight is read
    unless the grant is open, declared the checkpoint and was assigned the device. A
    model loaded that way runs a call only when the call passes its own `grant=`, and
    only while that grant is open: calls that share a model each run under the grant
    they pass, in whatever order they take turns. Leaving the grant's context waits for
    the calls running under it. A callback of such a call that leaves the context does
    not wait for the call it runs in: the grant refuses new calls at once and is
    released when that call returns."""

    def __init__(self, number: int, required: int, persistent: int, ranks: int, vision: bool) -> None:
        self.number = number
        self._ranks = ranks
        self._vision = vision
        self.required = required
        self.persistent = persistent

    def loaded(self, model: object) -> None:
        """`HostAdmission.loaded` for the grant's admission."""
        lib = _get_ffi()
        groups = _weight_groups((model,), self._vision) + _factor_groups((model,), self._ranks)
        if lib.dk_managed_grant_loaded(self.number, *_owner_array(groups)) == ctypes.c_size_t(-1).value:
            _raise_last_err(lib, "dk_managed_grant_loaded")

    def assign(self, backend: DinksterBackend, nbytes: int) -> int:
        """Give the call `backend` with a total limit of `nbytes`, set as `resize_budget`
        sets it, and return the limit. The backend is under managed execution from then
        on: it takes model memory only while a grant it was assigned to is open, and
        loads without a grant are refused on it. A backend the call cannot be given
        keeps its limit."""
        if not 0 < nbytes < ctypes.c_size_t(-1).value:
            raise ValueError("Expected a positive device budget in bytes")
        backend.sync_torch_inproc_vram()
        lib = _get_ffi()
        limit = int(lib.dk_managed_grant_assign_device(self.number, backend._handle, nbytes))
        if limit == ctypes.c_size_t(-1).value:
            _raise_last_err(lib, "dk_managed_grant_assign_device")
        # As for a direct caller, a budget the device's live allocations do not fit is a
        # MemoryError for the worker to act on.
        if not limit:
            raise MemoryError(f"Cannot fit live device allocations in {nbytes} bytes")
        backend.budget_gib = limit / (1024**3)
        return limit


@contextmanager
def managed_grant(
    weights: Sequence[dict[str, Any]], *, models: Sequence[object] = (),
    factors: Sequence[object] = (), ranks: int = 1, extra: int = 0,
    schedule: tuple[int, str] | None = None, vision: bool = False,
    conditioning: Mapping[str, Any] | None = None,
    latent: Sequence[int] | Mapping[str, Sequence[int]] | None = None,
) -> Iterator[ManagedGrant]:
    """Open a call's grant for as long as the context is open. The arguments are those
    of `admit_host`, which the grant's admission is made with; `weights` is also what the
    call may load, and `ranks` how many devices it may be assigned.

    A caller that plans for a grant describes each stream the sampler runs exactly, by
    the `shape` and `dtype` of its text as the caller holds it, never by stored bytes,
    with `tags` (the rows it passes a tag for) and `latents` (the values of each guide
    and reference latent it passes). A sampling call under the grant is refused when
    the prompts it hands over are not those streams. Copies Python makes of a stream
    before the runtime reads it go in `extra`.

    A call that samples names the sample it draws, and its grant lets it draw no other:
    `schedule`, and `latent`, the shape of the latent it starts from. That is the shape
    of the tensor for an image, or the shape of each stream by role for MiniMax H3."""
    call: dict[str, Any] = {"ranks": ranks, "extra": extra}
    if schedule is not None:
        call["schedule"] = {"steps": schedule[0], "sampler": schedule[1]}
    if conditioning is not None:
        call["conditioning"] = conditioning
    if latent is not None:
        call["latent"] = latent
    lib = _get_ffi()
    sizes = (ctypes.c_size_t * 2)()
    number = lib.dk_managed_grant_open(
        _host_spec(weights, **call), *_owner_array(_weight_groups(models, vision)),
        *_owner_array(_factor_groups(factors, ranks)), sizes,
    )
    if not number:
        _raise_last_err(lib, "dk_managed_grant_open")
    try:
        yield ManagedGrant(number, sizes[0], sizes[1], ranks, vision)
    finally:
        lib.dk_managed_grant_close(number)


def _load(
    lib: ctypes.CDLL, stage: str, grant: ManagedGrant | None, *args: Any, suffix: str = ""
) -> int:
    """Load a stage through `dk_<stage>_create`, or under `grant` through its managed
    counterpart, and return the handle. `suffix` names another load of the stage, such
    as `_on_backends`."""
    if grant is None:
        name = f"dk_{stage}_create{suffix}"
        handle = getattr(lib, name)(*args)
    else:
        name = f"dk_managed_{stage}_create{suffix}"
        handle = getattr(lib, name)(grant.number, *args)
    if not handle:
        _raise_last_err(lib, name)
    return handle


def _bind(lib: ctypes.CDLL, stage: str, grant: ManagedGrant | None, handle: int | None) -> None:
    """Bind `grant` to a handle for the native call the calling thread makes next on it.
    A handle that was loaded under a grant runs each call under the grant bound for that
    call, and the call takes the binding, so this comes immediately before every native
    call that runs the model. A caller without a grant binds nothing.

    The runtime cannot tell one call from another: a binding the thread does not use
    stays for the next native call it makes on the handle while the grant is live. A
    caller whose call fails after this and before it reaches the runtime therefore
    closes the grant, as leaving `managed_grant` does, or binds again before it calls
    the handle on that thread."""
    if grant is None:
        return
    name = f"dk_managed_{stage}_bind"
    if getattr(lib, name)(grant.number, handle) != 0:
        _raise_last_err(lib, name)


class DinksterDiffusionSampler(_DiffusionRanks, _AssignedDiffusionEngine):
    """Sample empty MiniMax-H3 AV latents on the host's assigned backends."""

    _family = "diffusion"

    def __init__(self, checkpoint_path: str | Path, *, backends: tuple[DinksterBackend, ...],
                 adapters: Sequence[tuple[str | Path, float]] = (),
                 grant: ManagedGrant | None = None) -> None:
        self._lock = Lock()
        files = json.dumps([(str(path), strength) for path, strength in adapters], allow_nan=False)
        super().__init__(checkpoint_path, backends=backends, _adapters=files.encode(), _grant=grant)
        self._weight_owners = self._lib.dk_diffusion_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)
        self._factor_owners: list[int] = []
        if adapters:
            self._track_factors()

    def _track_factors(self) -> None:
        for rank in range(len(self._factor_owners), self.num_gpus):
            group = self._lib.dk_diffusion_factor_owners(self._handle, rank)
            if not group:
                _raise_last_err(self._lib, "dk_diffusion_factor_owners")
            weakref.finalize(self, self._lib.dk_weight_owners_destroy, group)
            self._factor_owners.append(group)

    def _ranks_added(self) -> None:
        self.num_gpus = len(self.backends)
        if self._factor_owners:
            self._track_factors()

    def close(self) -> None:
        with self._lock:
            super().close()

    def sample_av(
        self, positive: memoryview, negative: memoryview | None, *,
        frames: int, height: int, width: int, audio_frames: int,
        seed: int, steps: int, cfg: float, sampler: str,
        sigmas: Sequence[float] | None = None,
        granted_devices: int | None = None,
        backends: Sequence[DinksterBackend] | None = None,
        attention: str | None = None,
        attention_schedule: str | None = None,
        attention_report: Callable[[str], None] | None = None,
        strategy: str = "auto",
        windows: dict[str, Any] | None = None,
        keyframes: tuple[tuple[int, memoryview], ...] = (),
        controls: Sequence[tuple[str | Path, memoryview, float, float, float]] = (),
        positive_tags: bytes = b"", negative_tags: bytes = b"",
        positive_images: tuple[memoryview, ...] = (), negative_images: tuple[memoryview, ...] = (),
        positive_prune_ratio: float = 0.0, negative_prune_ratio: float = 0.0,
        positive_audio: tuple[memoryview, ...] = (), negative_audio: tuple[memoryview, ...] = (),
        prefix: tuple[memoryview, memoryview] | None = None,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
        dispatch: Callable[[RankPlan], None] | None = None,
        grant: ManagedGrant | None = None,
    ) -> tuple[memoryview, memoryview]:
        """Return owned float32 video and audio buffers. The default schedule is simple.

        Euler also accepts `steps + 1` explicit sigmas strictly decreasing from 1 to 0.

        The sample may run on the ranks loaded on `backends`, the first of them as its
        rank zero, or else on the first `granted_devices` ranks. The runtime chooses the
        split from `strategy`, takes the first of those ranks the split uses, and
        reports its choice to `dispatch`, again when a later prediction of a preferred
        weights split moves its cut or leaves it no cut and the sample goes on with one
        device. Under a grant those
        are the ranks the grant's limits choose; `dispatch` is told their places among the
        devices the sample was handed.
        """
        if min(frames, height, width, audio_frames) < 1 or not 0 <= seed < 2**64:
            raise ValueError("Expected positive latent dimensions and a uint64 seed")
        entry = "dk_sample_conditioned_av_f32_with_events_v11"
        schedule: tuple[Any, ...] = ()
        if sigmas is not None:
            if not 1 <= steps <= 1000 or len(sigmas) != steps + 1:
                raise ValueError("Expected one more MiniMax sigma than steps (1 to 1000)")
            entry = "dk_sample_conditioned_av_f32_with_events_v12"
            schedule = ((ctypes.c_float * len(sigmas))(*sigmas), len(sigmas))

        def prompt(view: memoryview, tags: bytes, images: tuple[memoryview, ...],
                   clips: tuple[memoryview, ...], prune_ratio: float) -> _H3Prompt:
            if not 0 <= prune_ratio <= 0.95:
                raise ValueError("Expected a video reference prune ratio between 0 and 0.95")
            if view.format != "f" or view.ndim != 2 or view.shape[1] != 5120 or not view.c_contiguous:
                raise ValueError("Expected contiguous float32 [tokens, 5120] text")
            if tags and (len(tags) != view.shape[0] or max(tags) > 1):
                raise ValueError("Expected one vision or text tag per prompt row")
            # A readonly view can still have writable aliases or start at an offset.
            # The cast keeps the full bytes owner alive in _H3Prompt through callbacks.
            owner = view.obj
            count = view.nbytes // 4
            data = None
            if type(owner) is bytes and len(owner) == view.nbytes and count:
                ptr = ctypes.cast(ctypes.c_char_p(owner), ctypes.POINTER(ctypes.c_float))
                if ctypes.addressof(ptr.contents) % ctypes.alignment(ctypes.c_float) == 0:
                    data = ptr
            if data is None:
                data = (ctypes.c_float * count).from_buffer_copy(view)
            refs = (_H3Image * len(images))()
            for i, image in enumerate(images):
                if (image.format != "f" or not image.c_contiguous or image.ndim != 5
                        or image.shape[:2] != (1, 24) or min(image.shape[2:]) < 1):
                    raise ValueError("Expected a float32 [1, 24, T, H, W] visual reference latent")
                pixels = (ctypes.c_float * (image.nbytes // 4)).from_buffer_copy(image)
                ticks = image.shape[2]
                refs[i] = _H3Image(pixels, len(pixels), *image.shape[-2:], ticks, prune_ratio if ticks > 1 else 0.0)
            audio_refs = (_H3Audio * len(clips))()
            for i, clip in enumerate(clips):
                if (clip.format != "f" or not clip.c_contiguous or clip.ndim != 4
                        or clip.shape[:3] != (1, 32, 2) or not clip.shape[3]):
                    raise ValueError("Expected a float32 [1, 32, 2, T] reference audio latent")
                samples = (ctypes.c_float * (clip.nbytes // 4)).from_buffer_copy(clip)
                audio_refs[i] = _H3Audio(samples, len(samples))
            return _H3Prompt(data, count, tags, len(tags), refs, len(refs), audio_refs, len(audio_refs))

        pos = prompt(positive, positive_tags, positive_images, positive_audio, positive_prune_ratio)
        neg = prompt(negative, negative_tags, negative_images, negative_audio, negative_prune_ratio) if negative is not None else None
        guides = (_FrameGuide * len(keyframes))()
        for i, (frame, view) in enumerate(keyframes):
            if (not 0 <= frame < 2**64 or view.format != "f" or not view.c_contiguous
                    or view.shape != (1, 24, 1, height, width)):
                raise ValueError("Expected a nonnegative frame and a float32 [1, 24, 1, H, W] guide")
            data = (ctypes.c_float * (view.nbytes // 4)).from_buffer_copy(view)
            guides[i] = _FrameGuide(frame, data, len(data))
        slots = (_H3Control * len(controls))()
        for i, (checkpoint, hint, strength, start, end) in enumerate(controls):
            if (hint.format != "f" or not hint.c_contiguous or hint.ndim != 5
                    or hint.shape[0] != 1 or hint.shape[1] not in (24, 49)
                    or hint.shape[2:] != (frames, height, width)):
                raise ValueError("Expected a float32 [1, 24 or 49, T, H, W] MiniMax control hint")
            buf = ctypes.c_float * (hint.nbytes // 4)
            data = buf.from_buffer_copy(hint) if hint.readonly else buf.from_buffer(hint)
            slots[i] = _H3Control(str(checkpoint).encode(), data, len(data), hint.shape[1], strength, start, end)
        video = (ctypes.c_float * (24 * frames * height * width))()
        audio = (ctypes.c_float * (64 * audio_frames))()
        vp = ap = None
        if prefix is not None:
            v, a = prefix
            if (v.ndim != 5 or v.shape[:2] != (1, 24) or v.shape[3:] != (height, width)
                    or a.ndim != 4 or a.shape[:3] != (1, 32, 2)
                    or not 0 < v.shape[2] < frames or not 0 < a.shape[3] < audio_frames
                    or any(x.format != 'f' or not x.c_contiguous for x in prefix)):
                raise ValueError("Expected a shorter float32 AV prefix at the target resolution")
            vp = (ctypes.c_float * (v.nbytes // 4)).from_buffer_copy(v)
            ap = (ctypes.c_float * (a.nbytes // 4)).from_buffer_copy(a)
        events = _SampleEvents(cancelled, progress, dispatch)
        with self._lock, self._attention(attention_schedule, attention_report):
            ranks = self._granted_ranks(granted_devices, backends)
            _bind(self._lib, "diffusion", grant, self._handle)
            rc = getattr(self._lib, entry)(
                self._handle, ranks, len(ranks),
                seed, steps, cfg, sampler.encode(), attention.encode() if attention else None,
                strategy.encode(), json.dumps(windows or {}).encode(),
                pos, neg, guides, len(guides), slots, len(slots), vp, len(vp) if vp is not None else 0,
                ap, len(ap) if ap is not None else 0, frames, height, width, audio_frames,
                video, len(video), audio, len(audio),
                events.cancelled, events.progress, events.dispatch, *schedule,
            )
            if events.error is not None:
                raise events.error
            if rc != 0:
                _raise_last_err(self._lib, entry)
        return (
            memoryview(video).cast("B").cast("f", (1, 24, frames, height, width)),
            memoryview(audio).cast("B").cast("f", (1, 32, 2, audio_frames)),
        )


class DinksterMultiGpuFluxEngine(_MultiGpuDiffusionEngine):
    """Flux supports guidance, window and sequence splitting."""

    _family = "flux"

    def forward(
        self,
        x: Any,
        timestep: float,
        pos_context: Any,
        *,
        pos_y: Any | None = None,
        neg_context: Any | None = None,
        neg_y: Any | None = None,
        cfg_scale: float = 1.0,
        guidance: float | None = 3.5,
        step_idx: int = 0,
        mode: str = "auto",
    ) -> Any:
        import torch

        orig_dev, orig_dt = x.device, x.dtype
        x_f32 = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        b, c, h, w = x_f32.shape
        p_ctx = pos_context.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if p_ctx.ndim == 2:
            p_ctx = p_ctx.unsqueeze(0)
        pos_s_txt = int(p_ctx.shape[1])

        p_y_cpu = (
            pos_y.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if pos_y is not None
            else None
        )
        n_ctx = (
            neg_context.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if neg_context is not None
            else None
        )
        if n_ctx is not None and n_ctx.ndim == 2:
            n_ctx = n_ctx.unsqueeze(0)
        neg_s_txt = int(n_ctx.shape[1]) if n_ctx is not None else 0
        n_y_cpu = (
            neg_y.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if neg_y is not None
            else None
        )
        out_f32 = torch.empty_like(x_f32)

        rc = self._lib.dk_mgpu_flux_forward_f32(
            self._handle,
            str(mode).encode("utf-8"),
            ctypes.cast(x_f32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            x_f32.numel(),
            float(timestep),
            int(step_idx),
            ctypes.cast(p_ctx.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            p_ctx.numel(),
            pos_s_txt,
            ctypes.cast(p_y_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if p_y_cpu is not None
            else ctypes.POINTER(ctypes.c_float)(),
            p_y_cpu.numel() if p_y_cpu is not None else 0,
            float(guidance or 0.0),
            1 if guidance is not None else 0,
            ctypes.cast(n_ctx.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if n_ctx is not None
            else ctypes.POINTER(ctypes.c_float)(),
            n_ctx.numel() if n_ctx is not None else 0,
            neg_s_txt,
            ctypes.cast(n_y_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if n_y_cpu is not None
            else ctypes.POINTER(ctypes.c_float)(),
            n_y_cpu.numel() if n_y_cpu is not None else 0,
            float(cfg_scale),
            int(b),
            int(h),
            int(w),
            ctypes.cast(out_f32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out_f32.numel(),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_mgpu_flux_forward_f32")
        return out_f32.to(device=orig_dev, dtype=orig_dt)


class DinksterMultiGpuWanEngine(_MultiGpuDiffusionEngine):
    """Wan supports guidance and window splitting."""

    _family = "wan"

    def forward(
        self,
        x: Any,
        timestep: float,
        pos_context: Any,
        *,
        neg_context: Any | None = None,
        cfg_scale: float = 5.0,
        step_idx: int = 0,
        mode: str = "auto",
    ) -> Any:
        import torch

        orig_dev, orig_dt = x.device, x.dtype
        x_f32 = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        b, c, f_len, h, w = x_f32.shape
        p_ctx = pos_context.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if p_ctx.ndim == 2:
            p_ctx = p_ctx.unsqueeze(0)
        pos_s_txt = int(p_ctx.shape[1])
        n_ctx = (
            neg_context.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if neg_context is not None
            else None
        )
        if n_ctx is not None and n_ctx.ndim == 2:
            n_ctx = n_ctx.unsqueeze(0)
        neg_s_txt = int(n_ctx.shape[1]) if n_ctx is not None else 0
        out_f32 = torch.empty_like(x_f32)

        rc = self._lib.dk_mgpu_wan_forward_f32(
            self._handle,
            str(mode).encode("utf-8"),
            ctypes.cast(x_f32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            x_f32.numel(),
            float(timestep),
            int(step_idx),
            ctypes.cast(p_ctx.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            p_ctx.numel(),
            pos_s_txt,
            ctypes.cast(n_ctx.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if n_ctx is not None
            else ctypes.POINTER(ctypes.c_float)(),
            n_ctx.numel() if n_ctx is not None else 0,
            neg_s_txt,
            float(cfg_scale),
            int(b),
            int(f_len),
            int(h),
            int(w),
            ctypes.cast(out_f32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out_f32.numel(),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_mgpu_wan_forward_f32")
        return out_f32.to(device=orig_dev, dtype=orig_dt)


def decode_minimax_image_vae(
    backend: DinksterBackend,
    checkpoint_path: str | Path,
    latent: Any,
) -> Any:
    """Decodes `[C=24, H, W]` or `[1, 24, H, W]` or `[1, 24, 1, H, W]` latent via MiniMaxH3ImageVAE / PH3ImageVAE."""
    import torch

    lib = _get_ffi()
    lat = latent.detach().to(device="cpu", dtype=torch.float32)
    if lat.ndim == 5:
        lat = lat[0, :, 0]
    elif lat.ndim == 4:
        lat = lat[0]
    lat = lat.contiguous()
    _, lat_h, lat_w = lat.shape
    out_rgb = torch.empty((1, lat_h * 16, lat_w * 16, 3), dtype=torch.float32)
    rc = lib.dk_minimax_image_vae_decode_f32(
        backend._handle,
        str(checkpoint_path).encode("utf-8"),
        ctypes.cast(lat.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        lat.numel(),
        int(lat_h),
        int(lat_w),
        ctypes.cast(out_rgb.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        out_rgb.numel(),
    )
    if rc != 0:
        _raise_last_err(lib, "dk_minimax_image_vae_decode_f32")
    return out_rgb


class DinksterMiniMaxAudioVaeDecoder:
    """The MiniMax-H3 audio VAE decoder, loaded at its first use and kept: its weights give
    way to other users of the device between uses. Loading it when the workflow names it would
    put it on the device ahead of the text encoder and the diffusion model, which then push
    it off again."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = None

    def _ensure_loaded(self, grant: ManagedGrant | None) -> None:
        """Load with the first decode, under the grant of the call that makes it."""
        if self._handle:
            return
        self._handle = _load(
            self._lib, "minimax_audio_vae", grant, self.backend._handle, self._ckpt_b,
        )
        self._weight_owners = self._lib.dk_h3_audio_weight_owners(self._handle)

    _weight_owners: int | None = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_weight_owners_destroy(self._weight_owners)
            self._weight_owners = None
            self._lib.dk_minimax_audio_vae_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def decode(self, latent: Any, *, grant: ManagedGrant | None = None) -> Any:
        """Decodes a latent `[1, 32, 2, T]` to a waveform `[1, 800 * T, 2]`, float32 on the host."""
        import torch

        lat = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        out = self.decode_buffer(memoryview(lat.numpy()), grant=grant)
        return torch.frombuffer(out, dtype=torch.float32).reshape(out.shape)

    def decode_buffer(self, lat: memoryview, *, grant: ManagedGrant | None = None) -> memoryview:
        """`decode` for a buffer. In a worker that manages memory the call passes its
        `grant`, which the first decode also loads under."""
        if lat.ndim != 4 or lat.shape[:3] != (1, 32, 2) or not lat.shape[3]:
            raise ValueError(f"MiniMax-H3 audio latent has shape {lat.shape}, expected [1, 32, 2, T]")
        src = _f32_input(lat)
        self._ensure_loaded(grant)
        shape = (1, 800 * lat.shape[3], 2)
        out = (ctypes.c_float * prod(shape))()
        _bind(self._lib, "minimax_audio_vae", grant, self._handle)
        if self._lib.dk_minimax_audio_vae_decode_f32(self._handle, src, len(src), lat.shape[3], out, len(out)):
            _raise_last_err(self._lib, "dk_minimax_audio_vae_decode_f32")
        return memoryview(out).cast("B").cast("f", shape)

    @property
    def mapped_vmm_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_minimax_audio_vae_mapped_vmm_bytes(self._handle))

    @property
    def is_parked(self) -> bool:
        if not self._handle:
            return False
        return bool(self._lib.dk_minimax_audio_vae_is_parked(self._handle) != 0)

    def park_to_host(self) -> int:
        if not self._handle:
            return 0
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_minimax_audio_vae_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_minimax_audio_vae_park_to_host")
        return int(freed.value)


class DinksterMiniMaxFrameEncoder:
    """Encode guide images without loading the video decoder."""

    @property
    def mapped_vmm_bytes(self) -> int:
        return self._lib.dk_minimax_video_vae_mapped_vmm_bytes(self._handle) if self.close.alive else 0

    def park_to_host(self) -> int:
        if not self.close.alive:
            return 0
        freed = ctypes.c_size_t()
        if self._lib.dk_minimax_video_vae_park_to_host(self._handle, ctypes.byref(freed)):
            _raise_last_err(self._lib, "dk_minimax_video_vae_park_to_host")
        return freed.value

    def __init__(self, backend: DinksterBackend, checkpoint: str | Path, *,
                 grant: ManagedGrant | None = None) -> None:
        self.backend = backend
        self._lib = _get_ffi()
        self._handle = _load(
            self._lib, "h3_frame_encoder", grant, backend._handle, str(checkpoint).encode()
        )
        self.close = weakref.finalize(self, self._lib.dk_minimax_video_vae_destroy, self._handle)
        self._weight_owners = self._lib.dk_h3_frame_weight_owners(self._handle)
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def encode_buffer(self, pixels: memoryview, *, grant: ManagedGrant | None = None) -> memoryview:
        """Encode RGB frames to their latent. An encoder loaded with `grant=` encodes for
        a call that passes its own."""
        if not self.close.alive:
            raise RuntimeError("Frame encoder is closed")
        if (pixels.ndim not in (3, 4) or pixels.shape[-3] != 3 or pixels.format != "f"
                or not pixels.c_contiguous or pixels.readonly
                or pixels.shape[0] == 0 or any(n <= 0 or n % 16 for n in pixels.shape[-2:])):
            raise ValueError("Expected writable contiguous float32 RGB [3,H,W] or [T,3,H,W] with sides divisible by 16")
        height, width = pixels.shape[-2:]
        frames = pixels.shape[0] if pixels.ndim == 4 else 1
        ticks = 1 if frames == 1 else (frames + 16) // 17 * 5 - 3
        shape = (1, 24, ticks, height // 16, width // 16)
        out = (ctypes.c_float * (24 * ticks * shape[3] * shape[4]))()
        src = (ctypes.c_float * (frames * 3 * height * width)).from_buffer(pixels)
        _bind(self._lib, "minimax_video_vae", grant, self._handle)
        if self._lib.dk_minimax_video_vae_encode_f32(self._handle, src, frames, height, width, out, len(out)):
            _raise_last_err(self._lib, "dk_minimax_video_vae_encode_f32")
        return memoryview(out).cast("B").cast("f", shape)


class DinksterMiniMaxVideoVaeDecoder:
    """The MiniMax-H3 video VAE decoder, loaded at its first use and kept: its weights give
    way to other users of the device between uses. Loading it when the workflow names it would
    put it on the device ahead of the text encoder and the diffusion model, which then push
    it off again."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = None

    def _ensure_loaded(self, grant: ManagedGrant | None = None) -> None:
        """Load with the first use, under the grant of the call that makes it."""
        if self._handle:
            return
        self._handle = _load(
            self._lib, "minimax_video_vae", grant, self.backend._handle, self._ckpt_b,
        )
        self._weight_owners = self._lib.dk_h3_frame_weight_owners(self._handle)

    _weight_owners: int | None = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_weight_owners_destroy(self._weight_owners)
            self._weight_owners = None
            self._lib.dk_minimax_video_vae_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def encode_frame(self, pixels: Any) -> Any:
        """Encodes one frame `[3, H, W]` with values in `[-1, 1]` to its normalized latent
        `[1, 24, 1, H / 16, W / 16]`, float32 on the host."""
        import torch

        self._ensure_loaded()
        px = pixels.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if px.ndim != 3 or px.shape[0] != 3 or px.shape[1] % 16 or px.shape[2] % 16:
            raise ValueError(f"MiniMax-H3 frame has shape {tuple(px.shape)}, expected [3, H, W] with sides a multiple of 16")
        height, width = int(px.shape[1]), int(px.shape[2])
        out = torch.empty((1, 24, 1, height // 16, width // 16), dtype=torch.float32)
        rc = self._lib.dk_minimax_video_vae_encode_frame_f32(
            self._handle,
            ctypes.cast(px.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            height,
            width,
            ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out.numel(),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_minimax_video_vae_encode_frame_f32")
        return out

    def decode(self, latent: Any, *, grant: ManagedGrant | None = None) -> Any:
        """Decodes a latent `[1, 24, T, H, W]` to frames `[1, frames, 16 * H, 16 * W, 3]`,
        float32 on the host."""
        import torch

        lat = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        out = self.decode_buffer(memoryview(lat.numpy()), grant=grant)
        return torch.frombuffer(out, dtype=torch.float32).reshape(out.shape)

    def decode_buffer(self, lat: memoryview, *, grant: ManagedGrant | None = None) -> memoryview:
        """`decode` for a buffer. In a worker that manages memory the call passes its
        `grant`, which the first decode also loads under."""
        if lat.ndim != 5 or lat.shape[:2] != (1, 24) or not all(lat.shape[2:]):
            raise ValueError(f"MiniMax-H3 video latent has shape {lat.shape}, expected [1, 24, T, H, W]")
        src = _f32_input(lat)
        self._ensure_loaded(grant)
        shape = (ctypes.c_size_t * 5)()
        if self._lib.dk_minimax_video_vae_output_shape(self._handle, *lat.shape[2:], shape) != 0:
            raise RuntimeError("dk_minimax_video_vae_output_shape failed")
        out = (ctypes.c_float * prod(shape))()
        _bind(self._lib, "minimax_video_vae", grant, self._handle)
        if self._lib.dk_minimax_video_vae_decode_f32(self._handle, src, len(src), *lat.shape[2:], out, len(out)):
            _raise_last_err(self._lib, "dk_minimax_video_vae_decode_f32")
        return memoryview(out).cast("B").cast("f", tuple(shape))

    @property
    def mapped_vmm_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.dk_minimax_video_vae_mapped_vmm_bytes(self._handle))

    @property
    def is_parked(self) -> bool:
        if not self._handle:
            return False
        return bool(self._lib.dk_minimax_video_vae_is_parked(self._handle) != 0)

    def park_to_host(self) -> int:
        if not self._handle:
            return 0
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_minimax_video_vae_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_minimax_video_vae_park_to_host")
        return int(freed.value)


class DinksterQwen3VlPrefixCache:
    """Host snapshot of one encoder's hidden states, keys and values. Release with close()."""

    def __init__(self, lib: ctypes.CDLL, handle: int, prefix_len: int) -> None:
        self._lib = lib
        self._handle: int | None = handle
        self.prefix_len = prefix_len

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_qwen3vl_prefix_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class DinksterQwen3VlEncoder:
    """Qwen3-VL encoder with reusable prefixes bound to this encoder instance.

    An encoder loaded with `grant=` runs each call under the `grant=` that call passes.
    Its vision tower loads with the first prompt that has images, under a grant that
    declared it.

    `backend` is the device of a whole encoder, or a sequence of the devices of a split
    one, with `method` as `text_encoder_ranks` chose it: `pp` for a pipeline with a stage
    on each device, in their order, or `tp` for a tensor parallel rank on each, which a
    grant has to have declared with `tp_ranks` of that many. A split encoder encodes
    text. Prompts with images and cached prefixes run on a whole encoder only and are
    refused on a split one. A load the runtime cannot make as asked raises, and nothing
    stands in for it."""

    def __init__(self, backend: DinksterBackend | Sequence[DinksterBackend],
                 checkpoint_path: str | Path, *, grant: ManagedGrant | None = None,
                 method: str = "single") -> None:
        self._lib = _get_ffi()
        self.backends = (backend,) if isinstance(backend, DinksterBackend) else tuple(backend)
        if not self.backends:
            raise ValueError("Expected at least one backend")
        self.backend = self.backends[0]
        handles = (ctypes.c_void_p * len(self.backends))(*(be._handle for be in self.backends))
        self._handle = _load(
            self._lib, "qwen3vl_encoder", grant, handles, len(handles), method.encode(),
            str(checkpoint_path).encode("utf-8"), suffix="_on_backends",
        )
        self.hidden_size = int(self._lib.dk_qwen3vl_encoder_hidden_size(self._handle))
        # What the encoder runs as: its `method`, its `parts` in the order of
        # `backends` with the `device`, `backend` kind, `layers` and `rank` of each, the
        # `handoff` between them and the `activations` a pass keeps.
        self.dispatch: dict[str, Any] = json.loads(
            self._lib.dk_qwen3vl_encoder_dispatch(self._handle)
        )
        self._weight_owners = self._lib.dk_qwen3vl_weight_owners(self._handle)
        self._vision_owners = None
        weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._weight_owners)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_qwen3vl_encoder_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _token_buffers(ids: list[int], tags: list[int] | None) -> tuple[Any, Any]:
        # The native call takes one length for both arrays. Empty suffixes still need
        # valid pointers for Rust's zero-length slices.
        n = len(ids)
        if tags is not None and len(tags) != n:
            raise ValueError("Expected one modality tag per token")
        tokens = ctypes.c_int64 * n
        return tokens(*ids), tokens(*([1] * n if tags is None else tags))

    def encode(
        self, token_ids: list[int], modality_tags: list[int] | None = None, *,
        grant: ManagedGrant | None = None,
    ) -> Any:
        import torch

        features = self.encode_buffer(token_ids, modality_tags, grant=grant)
        return torch.frombuffer(features, dtype=torch.float32).reshape(features.shape)

    def encode_buffer(
        self, token_ids: list[int], modality_tags: list[int] | None = None, *,
        grant: ManagedGrant | None = None,
    ) -> memoryview:
        """Return owned contiguous f32 [tokens, hidden_size] independent of the encoder."""
        n = len(token_ids)
        if not n:
            raise ValueError("Expected at least one token")
        ids, tags = self._token_buffers(token_ids, modality_tags)
        out = (ctypes.c_float * (n * self.hidden_size))()
        _bind(self._lib, "qwen3vl_encoder", grant, self._handle)
        rc = self._lib.dk_qwen3vl_encoder_encode(self._handle, ids, tags, n, out, len(out))
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen3vl_encoder_encode")
        return memoryview(out).cast("B").cast("f", (n, self.hidden_size))

    def encode_images(
        self,
        token_ids: list[int],
        modality_tags: list[int],
        images: list[tuple[int, int, int, Any]],
        *,
        grant: ManagedGrant | None = None,
    ) -> Any:
        """Encodes a prompt with images through the vision tower and the encoder.

        Each image is `(index, grid_h, grid_w, patches)`: it stands at tokens `index..`,
        one token per 2 by 2 patches, and `patches` is the processor's
        `[grid_h * grid_w, 1536]` float tensor. The token ids at those positions are not read.
        """
        import torch

        buffers = [
            (i, h, w, memoryview(p.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()))
            for i, h, w, p in images
        ]
        features = self.encode_images_buffer(token_ids, modality_tags, buffers, grant=grant)
        return torch.frombuffer(features, dtype=torch.float32).reshape(features.shape)

    def encode_images_buffer(
        self,
        token_ids: list[int],
        modality_tags: list[int],
        images: list[tuple[int, int, int, memoryview]],
        *,
        grant: ManagedGrant | None = None,
    ) -> memoryview:
        """Return owned f32 hidden states for a prompt with merged 2x2 vision tokens."""
        n = len(token_ids)
        count = len(images)
        if not count:
            return self.encode_buffer(token_ids, modality_tags, grant=grant)
        ids, tags = self._token_buffers(token_ids, modality_tags)
        end = 0
        for start, h, w, view in images:
            if (start < end or h <= 0 or w <= 0 or h % 2 or w % 2 or start + h * w // 4 > n
                    or view.shape != (h * w, 1536) or view.format != "f" or not view.c_contiguous):
                raise ValueError("Expected ordered image spans with float32 [grid_h * grid_w, 1536] patches")
            end = start + h * w // 4
        size_array = ctypes.c_size_t * count
        index = size_array(*[int(im[0]) for im in images])
        grid_h = size_array(*[int(im[1]) for im in images])
        grid_w = size_array(*[int(im[2]) for im in images])
        first = images[0][3]
        if count == 1 and not first.readonly:
            patches = (ctypes.c_float * (first.nbytes // 4)).from_buffer(first)
        else:
            packed = bytearray().join(view.cast("B") for _, _, _, view in images)
            patches = (ctypes.c_float * (len(packed) // 4)).from_buffer(packed)
        out = (ctypes.c_float * (n * self.hidden_size))()
        _bind(self._lib, "qwen3vl_encoder", grant, self._handle)
        rc = self._lib.dk_qwen3vl_encoder_encode_images(
            self._handle,
            ids,
            tags,
            n,
            count,
            index,
            grid_h,
            grid_w,
            patches,
            len(patches),
            out,
            len(out),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen3vl_encoder_encode_images")
        if not self._vision_owners:
            self._vision_owners = self._lib.dk_qwen3vl_vision_owners(self._handle)
            weakref.finalize(self, self._lib.dk_weight_owners_destroy, self._vision_owners)
        return memoryview(out).cast("B").cast("f", (n, self.hidden_size))

    def cache_prefix(
        self,
        prefix_ids: list[int],
        prefix_tags: list[int] | None = None,
        *,
        grant: ManagedGrant | None = None,
    ) -> DinksterQwen3VlPrefixCache:
        n = len(prefix_ids)
        ids, tags = self._token_buffers(prefix_ids, prefix_tags)
        _bind(self._lib, "qwen3vl_encoder", grant, self._handle)
        ph = self._lib.dk_qwen3vl_encoder_cache_prefix(
            self._handle,
            ids,
            tags,
            n,
        )
        if not ph:
            _raise_last_err(self._lib, "dk_qwen3vl_encoder_cache_prefix")
        return DinksterQwen3VlPrefixCache(self._lib, ph, n)

    def encode_with_prefix(
        self,
        prefix: DinksterQwen3VlPrefixCache,
        suffix_ids: list[int],
        suffix_tags: list[int] | None = None,
        *,
        grant: ManagedGrant | None = None,
    ) -> Any:
        import torch

        sn = len(suffix_ids)
        total_n = prefix.prefix_len + sn
        ids, tags = self._token_buffers(suffix_ids, suffix_tags)
        out = torch.empty((total_n, self.hidden_size), dtype=torch.float32)
        _bind(self._lib, "qwen3vl_encoder", grant, self._handle)
        rc = self._lib.dk_qwen3vl_encoder_encode_with_prefix(
            self._handle,
            prefix._handle,
            ids,
            tags,
            sn,
            ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            out.numel(),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen3vl_encoder_encode_with_prefix")
        return out

    @property
    def mapped_vmm_bytes(self) -> int:
        return self._lib.dk_qwen3vl_mapped_vmm_bytes(self._handle) if self._handle else 0

    def mapped_bytes_by_rank(self) -> list[int]:
        """Device bytes each part of the encoder holds now, in the order of `backends`."""
        sizes = (ctypes.c_size_t * len(self.backends))()
        if self._handle:
            self._lib.dk_qwen3vl_mapped_bytes_by_device(self._handle, sizes, len(sizes))
        return list(sizes)

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_qwen3vl_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen3vl_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0, *, grant: ManagedGrant | None = None) -> int:
        mapped = ctypes.c_size_t(0)
        _bind(self._lib, "qwen3vl_encoder", grant, self._handle)
        rc = self._lib.dk_qwen3vl_resume_on_gpu(
            self._handle,
            int(headroom_bytes),
            ctypes.byref(mapped),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen3vl_resume_on_gpu")
        return int(mapped.value)


class DinksterNextDiTEngine:
    """Native NextDiT (`Z-Image`, `Lumina2`, `OmniGen2`) GPU engine."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._handle = self._lib.dk_nextdit_engine_create(
            backend._handle,
            str(checkpoint_path).encode("utf-8"),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_nextdit_engine_create")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_nextdit_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def forward(self, x: Any, timesteps: Any, context: Any) -> Any:
        import torch

        x_c = x.contiguous()
        t_c = timesteps.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
        ctx_bf16 = context.to(device=x_c.device, dtype=torch.bfloat16).contiguous()
        out = torch.empty_like(x_c)
        stream_ptr = torch.cuda.current_stream(x_c.device).cuda_stream
        b, c, h, w = x_c.shape
        b_ctx, s_cap, _ = ctx_bf16.shape
        rc = self._lib.dk_nextdit_forward_device(
            self._handle,
            ctypes.c_void_p(x_c.data_ptr()),
            b,
            c,
            h,
            w,
            _torch_dtype_code(x_c.dtype),
            ctypes.cast(t_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            t_c.numel(),
            ctypes.c_void_p(ctx_bf16.data_ptr()),
            b_ctx,
            s_cap,
            ctypes.c_void_p(out.data_ptr()),
            _torch_dtype_code(out.dtype),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_nextdit_forward_device")
        return out

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_nextdit_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_nextdit_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        mapped = ctypes.c_size_t(0)
        rc = self._lib.dk_nextdit_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, "dk_nextdit_resume_on_gpu")
        return int(mapped.value)


class DinksterQwenImageEngine:
    """Native `Qwen-Image` MMDiT GPU engine (`BF16`, `FP8`, `INT8`, `W4A8`, `NVFP4`, `SVDQuant`)."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._handle = self._lib.dk_qwen_image_engine_create(
            backend._handle,
            str(checkpoint_path).encode("utf-8"),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_qwen_image_engine_create")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_qwen_image_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def forward(self, x: Any, timesteps: Any, context: Any) -> Any:
        import torch

        squeezed = False
        if x.ndim == 5 and x.shape[2] == 1:
            x_4d = x.squeeze(2).contiguous()
            squeezed = True
        else:
            x_4d = x.contiguous()
        t_c = timesteps.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1)
        ctx_bf16 = context.to(device=x_4d.device, dtype=torch.bfloat16).contiguous()
        out = torch.empty_like(x_4d)
        stream_ptr = torch.cuda.current_stream(x_4d.device).cuda_stream
        b, _, h, w = x_4d.shape
        _, s_txt, _ = ctx_bf16.shape
        rc = self._lib.dk_qwen_image_forward_device(
            self._handle,
            ctypes.c_void_p(x_4d.data_ptr()),
            _torch_dtype_code(x_4d.dtype),
            ctypes.cast(t_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            t_c.numel(),
            ctypes.c_void_p(ctx_bf16.data_ptr()),
            s_txt,
            ctypes.c_void_p(out.data_ptr()),
            _torch_dtype_code(out.dtype),
            b,
            h,
            w,
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen_image_forward_device")
        return out.unsqueeze(2) if squeezed else out

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_qwen_image_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen_image_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        mapped = ctypes.c_size_t(0)
        rc = self._lib.dk_qwen_image_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, "dk_qwen_image_resume_on_gpu")
        return int(mapped.value)


class DinksterWanVaeEngine:
    """Native causal 3D `Wan 2.1 VAE` (`z=16`) & `Wan 2.2 VAE` (`z=48, patch_size=2`) GPU encoder/decoder."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._handle = self._lib.dk_wan_vae_engine_create(
            backend._handle,
            str(checkpoint_path).encode("utf-8"),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_wan_vae_engine_create")
        self.z_dim = int(self._lib.dk_wan_vae_z_dim(self._handle))
        self.patch_size = int(self._lib.dk_wan_vae_patch_size(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_wan_vae_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def decode(self, z: Any) -> Any:
        import torch

        z_c = z.contiguous()
        b, _, t_lat, h_lat, w_lat = z_c.shape
        t_vid = 1 if t_lat == 1 else 1 + 4 * (t_lat - 1)
        h_vid = h_lat * 8 * self.patch_size
        w_vid = w_lat * 8 * self.patch_size
        out = torch.empty((b, 3, t_vid, h_vid, w_vid), device=z_c.device, dtype=z_c.dtype)
        stream_ptr = torch.cuda.current_stream(z_c.device).cuda_stream
        rc = self._lib.dk_wan_vae_decode_device(
            self._handle,
            ctypes.c_void_p(z_c.data_ptr()),
            _torch_dtype_code(z_c.dtype),
            ctypes.c_void_p(out.data_ptr()),
            _torch_dtype_code(out.dtype),
            b,
            t_lat,
            h_lat,
            w_lat,
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_vae_decode_device")
        return out

    def encode(self, video: Any) -> Any:
        import torch

        v_c = video.contiguous()
        b, _, t_vid, h_vid, w_vid = v_c.shape
        t_lat = 1 + (t_vid - 1) // 4
        h_lat = h_vid // (8 * self.patch_size)
        w_lat = w_vid // (8 * self.patch_size)
        out = torch.empty((b, self.z_dim, t_lat, h_lat, w_lat), device=v_c.device, dtype=v_c.dtype)
        stream_ptr = torch.cuda.current_stream(v_c.device).cuda_stream
        rc = self._lib.dk_wan_vae_encode_device(
            self._handle,
            ctypes.c_void_p(v_c.data_ptr()),
            _torch_dtype_code(v_c.dtype),
            ctypes.c_void_p(out.data_ptr()),
            _torch_dtype_code(out.dtype),
            b,
            t_vid,
            h_vid,
            w_vid,
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_vae_encode_device")
        return out

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_wan_vae_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_vae_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        mapped = ctypes.c_size_t(0)
        rc = self._lib.dk_wan_vae_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, "dk_wan_vae_resume_on_gpu")
        return int(mapped.value)


class DinksterClipTextEngine:
    """Native `CLIP-L` / `CLIP-G` GPU text encoder."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._handle = self._lib.dk_clip_text_engine_create(
            backend._handle,
            str(checkpoint_path).encode("utf-8"),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_clip_text_engine_create")
        self.hidden_size = int(self._lib.dk_clip_text_hidden_size(self._handle))
        self.has_projection = bool(self._lib.dk_clip_text_has_projection(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_clip_text_engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def encode_ids(self, token_ids_2d: Any) -> dict[str, Any]:
        import torch

        ids = torch.as_tensor(token_ids_2d, dtype=torch.int32).cpu().contiguous()
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        b, s = ids.shape
        final_h = torch.empty((b, s, self.hidden_size), dtype=torch.float32)
        penult_h = torch.empty((b, s, self.hidden_size), dtype=torch.float32)
        pooled = torch.empty((b, self.hidden_size), dtype=torch.float32)
        proj = torch.empty((b, self.hidden_size), dtype=torch.float32) if self.has_projection else None
        rc = self._lib.dk_clip_text_encode_ids(
            self._handle,
            ctypes.cast(ids.data_ptr(), ctypes.POINTER(ctypes.c_uint32)),
            b,
            s,
            ctypes.cast(final_h.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(penult_h.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(pooled.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(proj.data_ptr(), ctypes.POINTER(ctypes.c_float))
            if proj is not None
            else ctypes.POINTER(ctypes.c_float)(),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_clip_text_encode_ids")
        return {
            "final_hidden": final_h,
            "penultimate_hidden": penult_h,
            "pooled": pooled,
            "projected_pooled": proj,
        }

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_clip_text_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_clip_text_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        mapped = ctypes.c_size_t(0)
        rc = self._lib.dk_clip_text_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, "dk_clip_text_resume_on_gpu")
        return int(mapped.value)


class DinksterT5EncoderEngine:
    """Native `T5-XXL` / `UMT5-XXL` GPU text encoder."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._handle = self._lib.dk_t5_encoder_create(
            backend._handle,
            str(checkpoint_path).encode("utf-8"),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_t5_encoder_create")
        self.hidden_size = int(self._lib.dk_t5_encoder_hidden_size(self._handle))
        self.is_umt5 = bool(self._lib.dk_t5_encoder_is_umt5(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_t5_encoder_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def encode_ids(self, token_ids_2d: Any) -> Any:
        import torch

        ids = torch.as_tensor(token_ids_2d, dtype=torch.int32).cpu().contiguous()
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        b, s = ids.shape
        out = torch.empty((b, s, self.hidden_size), dtype=torch.float32)
        rc = self._lib.dk_t5_encoder_encode_ids(
            self._handle,
            ctypes.cast(ids.data_ptr(), ctypes.POINTER(ctypes.c_uint32)),
            b,
            s,
            ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_t5_encoder_encode_ids")
        return out

    def park_to_host(self) -> int:
        freed = ctypes.c_size_t(0)
        rc = self._lib.dk_t5_encoder_park_to_host(self._handle, ctypes.byref(freed))
        if rc != 0:
            _raise_last_err(self._lib, "dk_t5_encoder_park_to_host")
        return int(freed.value)

    def resume_on_gpu(self, headroom_bytes: int = 0) -> int:
        mapped = ctypes.c_size_t(0)
        rc = self._lib.dk_t5_encoder_resume_on_gpu(self._handle, int(headroom_bytes), ctypes.byref(mapped))
        if rc != 0:
            _raise_last_err(self._lib, "dk_t5_encoder_resume_on_gpu")
        return int(mapped.value)
