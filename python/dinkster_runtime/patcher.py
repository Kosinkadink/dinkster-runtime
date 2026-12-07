"""Drop-in `ModelPatcher` bridge enabling unmodified `dinkster-inference` and `dinkster-nodes`
workflows (`CFGGuider`, `KSampler`, `EasyCache`, `LazyCache`, `BlockSparseAttention`,
`ContextWindowsManual`, `MiniMaxH3ImageToVideo`, `MiniMaxH3AddGuide`, `MiniMaxH3ReferenceToVideo`)
to execute directly on `dinkster-runtime` with zero PyTorch DiT VRAM residency."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

_LIB_CACHE: ctypes.CDLL | None = None


def _find_ffi_library() -> Path:
    env_path = os.environ.get("DINKSTER_FFI_LIB")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    prefix = "" if sys.platform == "win32" else "lib"
    lib_name = f"{prefix}dinkster_ffi{ext}"

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / lib_name)

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "target" / "release" / lib_name)
    candidates.append(repo_root.parent / "target" / "release" / lib_name)

    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        f"Could not locate {lib_name}. Build with `cargo build --release -p dinkster-ffi` "
        f"or set DINKSTER_FFI_LIB=/path/to/{lib_name}."
    )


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

    lib.dk_backend_hardware_delta_bytes.argtypes = [ctypes.c_void_p]
    lib.dk_backend_hardware_delta_bytes.restype = ctypes.c_size_t

    lib.dk_backend_reset_peak_stats.argtypes = [ctypes.c_void_p]
    lib.dk_backend_reset_peak_stats.restype = None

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

    lib.dk_llm_engine_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_float,
    ]
    lib.dk_llm_engine_create.restype = ctypes.c_void_p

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

    def __init__(self, budget_gib: float = 24.0) -> None:
        self._lib = _get_ffi()
        self.budget_gib = float(budget_gib)
        budget_bytes = int(self.budget_gib * (1024**3))
        self._handle = self._lib.dk_backend_create(budget_bytes)
        if not self._handle:
            _raise_last_err(self._lib, "dk_backend_create")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_backend_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def peak_vmm_bytes(self) -> int:
        return int(self._lib.dk_backend_peak_vram_bytes(self._handle))

    @property
    def hardware_delta_bytes(self) -> int:
        return int(self._lib.dk_backend_hardware_delta_bytes(self._handle))

    def reset_peak_stats(self) -> None:
        self._lib.dk_backend_reset_peak_stats(self._handle)


class DinksterH3Engine:
    """Persistent MiniMax H3 engine wrapping `MiniMaxH3Engine` over C-ABI."""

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
        self._init_cap_s_len = int(init_cap_s_len)
        self._init_max_embed_rows = int(init_max_embed_rows)
        self._init_max_t_slots = int(init_max_t_slots)
        self._attn_meta = dict(attn_meta or {})
        self._prehoist_ts = list(prehoist_ts) if prehoist_ts else None
        self._extra_vmm_headroom_bytes = int(extra_vmm_headroom_bytes)
        self._handle = None
        self._cached_ctx_entry: tuple[Any, Any, int] | None = None
        self._cached_tags_entry: tuple[Any, Any] | None = None
        self._refined_text_cache: tuple[Any, Any] | None = None

    def _ensure_loaded(
        self,
        req_s_len: int = 0,
        req_embed_rows: int = 0,
        req_t_slots: int = 0,
        window_meta: dict[str, Any] | None = None,
        vid_t: int = 0,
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

        extra_hr = self._extra_vmm_headroom_bytes
        if extra_hr == 0 and window_meta is not None and getattr(self.backend, "budget_gib", 24.0) >= 11.0:
            ctx_len = max(1, int(window_meta.get("context_length", 17)))
            ov = min(ctx_len - 1, int(window_meta.get("context_overlap", 5)))
            step = max(1, ctx_len - ov)
            est_windows = max(2, (max(vid_t, ctx_len) + step - 1) // step + 1)
            extra_hr = est_windows * (64 << 20)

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
            extra_hr,
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_h3_engine_create")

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

    def refine_text(self, qwen_hidden_torch: Any) -> Any:
        import torch

        t_bf16 = qwen_hidden_torch.detach().to(device="cpu", dtype=torch.bfloat16)
        t_cpu = t_bf16.to(dtype=torch.float32).contiguous()
        if t_cpu.ndim == 3:
            t_cpu = t_cpu[0]
        flat = t_bf16.reshape(-1).view(torch.uint16)
        n_el = int(flat.numel())
        head_b = flat[: min(16, n_el)].numpy().tobytes()
        tail_b = flat[max(0, n_el - 16) :].numpy().tobytes()
        cache_key = (tuple(t_cpu.shape), head_b, tail_b)
        if self._refined_text_cache is not None and self._refined_text_cache[0] == cache_key:
            return self._refined_text_cache[1].to(device=qwen_hidden_torch.device)

        text_len = int(t_cpu.shape[0])
        out_u8 = torch.empty((text_len * 5376 * 2,), dtype=torch.uint8, device="cpu")
        if self._handle is None:
            rc = self._lib.dk_h3_refine_text_standalone(
                self.backend._handle,
                self._ckpt_b,
                self._lora_b,
                self._lora_strength,
                ctypes.cast(t_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                text_len,
                ctypes.cast(out_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_refine_text_standalone")
        else:
            rc = self._lib.dk_h3_refine_text(
                self._handle,
                ctypes.cast(t_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                text_len,
                ctypes.cast(out_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_h3_refine_text")
        refined_cpu = out_u8.view(torch.bfloat16).reshape(1, text_len, 5376)
        self._refined_text_cache = (cache_key, refined_cpu)
        return refined_cpu.to(device=qwen_hidden_torch.device)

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

        ctx_id = (int(context_bf16.data_ptr()), tuple(context_bf16.shape))
        if self._cached_ctx_entry is not None and self._cached_ctx_entry[0] == ctx_id:
            _, ctx_u8, text_len = self._cached_ctx_entry
        else:
            ctx_cpu = context_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if ctx_cpu.ndim == 3:
                ctx_cpu = ctx_cpu[0]
            text_len = int(ctx_cpu.shape[0])
            ctx_u8 = ctx_cpu.view(torch.uint8).reshape(-1)
            self._cached_ctx_entry = (ctx_id, ctx_u8, text_len)

        tags_t = payload.get("text_token_tags")
        if tags_t is not None:
            t_id = (int(tags_t.data_ptr()), int(tags_t.numel()))
            if self._cached_tags_entry is not None and self._cached_tags_entry[0] == t_id:
                tags_cpu = self._cached_tags_entry[1]
            else:
                tags_cpu = tags_t.detach().to(device="cpu", dtype=torch.int64).reshape(-1).contiguous()
                self._cached_tags_entry = (t_id, tags_cpu)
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

        eff_t = min(int(vid_t), int(window_meta["context_length"]) + 1) if window_meta else int(vid_t)
        est_s_len = ((eff_t * ((orig_h + 1) // 2) * ((orig_w + 1) // 2) + aud_t + text_len + 4096 + 127) // 128) * 128
        self._ensure_loaded(
            req_s_len=est_s_len,
            req_embed_rows=est_s_len,
            req_t_slots=max(8, 4 + 2 * (len(kf_descs) + len(ref_descs))),
            window_meta=window_meta,
            vid_t=int(vid_t),
        )

        # Zero-Copy GPU Device-Pointer fast path whenever `video_x` is on CUDA and non-windowed!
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
        self._cached_ctx_entry: tuple[Any, Any, Any, int] | None = None
        self._preproc_text_cache: tuple[Any, Any] | None = None
        self._pending_sigmas: list[float] | None = None

    def prehoist_sigmas(self, sigmas: list[float]) -> None:
        self._pending_sigmas = [float(s) for s in sigmas if float(s) > 0.0]
        if self._handle is not None and self._pending_sigmas:
            arr_t = ctypes.c_float * len(self._pending_sigmas)
            s_arr = arr_t(*self._pending_sigmas)
            self._lib.dk_ltx2_prehoist_sigmas(
                self._handle,
                ctypes.cast(s_arr, ctypes.POINTER(ctypes.c_float)),
                len(self._pending_sigmas),
            )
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
        import math
        import torch

        c_cpu = context_torch.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if c_cpu.ndim == 3:
            c_cpu = c_cpu[0]
        flat = c_cpu.reshape(-1)
        n_el = int(flat.numel())
        head_b = flat[: min(16, n_el)].numpy().tobytes()
        tail_b = flat[max(0, n_el - 16) :].numpy().tobytes()
        cache_key = (tuple(c_cpu.shape), head_b, tail_b)
        if self._preproc_text_cache is not None and self._preproc_text_cache[0] == cache_key:
            return self._preproc_text_cache[1].to(device=context_torch.device)

        t_in = int(c_cpu.shape[0])
        s_conn = math.ceil(max(1024, t_in) / 128) * 128
        out_v_u8 = torch.empty((s_conn * 4096 * 2,), dtype=torch.uint8, device="cpu")
        out_a_u8 = torch.empty((s_conn * 2048 * 2,), dtype=torch.uint8, device="cpu")
        s_out = ctypes.c_size_t(0)
        if self._handle is None:
            rc = self._lib.dk_ltx2_preprocess_text_standalone(
                self.backend._handle,
                self._ckpt_b,
                ctypes.cast(c_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                t_in,
                ctypes.cast(out_v_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(out_a_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(s_out),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_ltx2_preprocess_text_standalone")
        else:
            rc = self._lib.dk_ltx2_preprocess_text(
                self._handle,
                ctypes.cast(c_cpu.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                t_in,
                ctypes.cast(out_v_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(out_a_u8.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(s_out),
            )
            if rc != 0:
                _raise_last_err(self._lib, "dk_ltx2_preprocess_text")
        v_bf16 = out_v_u8.view(torch.bfloat16).reshape(1, s_conn, 4096)
        a_bf16 = out_a_u8.view(torch.bfloat16).reshape(1, s_conn, 2048)
        cat_cpu = torch.cat((v_bf16, a_bf16), dim=-1)
        self._preproc_text_cache = (cache_key, cat_cpu)
        return cat_cpu.to(device=context_torch.device)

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

        dev = video_x.device
        vid_dtype = video_x.dtype
        aud_dtype = audio_x.dtype if audio_x is not None else vid_dtype

        ctx_id = (int(context_bf16.data_ptr()), tuple(context_bf16.shape))
        if self._cached_ctx_entry is not None and self._cached_ctx_entry[0] == ctx_id:
            _, v_ctx_u8, a_ctx_u8, ctx_tok = self._cached_ctx_entry
        else:
            ctx_cpu = context_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if ctx_cpu.ndim == 3:
                ctx_cpu = ctx_cpu[0]
            ctx_tok = int(ctx_cpu.shape[0])
            v_ctx_u8 = ctx_cpu[:, :4096].contiguous().view(torch.uint8).reshape(-1)
            a_ctx_u8 = ctx_cpu[:, 4096:6144].contiguous().view(torch.uint8).reshape(-1)
            self._cached_ctx_entry = (ctx_id, v_ctx_u8, a_ctx_u8, ctx_tok)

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
    """SOTA Autoregressive LLM / VLM Decode Engine wrapping `Qwen3LlmModel` over C-ABI."""

    def __init__(
        self,
        backend: DinksterBackend,
        checkpoint_path: str | Path,
        max_seq_len: int = 2048,
        max_prefill_len: int = 1024,
        rope_theta_override: float = 0.0,
    ) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = self._lib.dk_llm_engine_create(
            self.backend._handle,
            self._ckpt_b,
            int(max_seq_len),
            int(max_prefill_len),
            float(rope_theta_override),
        )
        if not self._handle:
            _raise_last_err(self._lib, "dk_llm_engine_create")

    def close(self) -> None:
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
    ) -> tuple[list[int], dict[str, Any]]:
        p_len = len(prompt_ids)
        p_arr = (ctypes.c_int32 * p_len)(*(int(x) for x in prompt_ids))
        out_arr = (ctypes.c_int32 * max_new_tokens)()
        m_arr = (ctypes.c_double * 8)()
        rc = self._lib.dk_llm_generate(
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
        )
        if rc != 0:
            _raise_last_err(self._lib, "dk_llm_generate")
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


class DinksterUnetEngine:
    """Unified Convolutional UNet Engine (`SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`)
    with native `AnimateDiff-Evolved` motion modules and Whole-UNet CUDA Graph capture."""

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


class DinksterFluxEngine:
    """Unified Hybrid MMDiT Engine (`Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`) over C-ABI."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self._lib = _get_ffi()
        self.backend = backend
        self._ckpt_b = str(checkpoint_path).encode("utf-8")
        self._handle = None

    def _ensure_loaded(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._lib.dk_flux_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_flux_engine_create")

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


class DinksterWanEngine:
    """Unified Cross-Attention Video DiT Engine (`Wan 2.1` & `Wan 2.2` `1.3B` / `5B TI2V` / `14B` T2V & I2V)."""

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

    def _ensure_loaded(self) -> None:
        if self._handle is not None:
            return
        self._handle = self._lib.dk_wan_engine_create(self.backend._handle, self._ckpt_b)
        if not self._handle:
            _raise_last_err(self._lib, "dk_wan_engine_create")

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

        step_idx = int(getattr(self._inner, "_step", 0))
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
            self._inner._step = step_idx + 1


def _extract_attn_meta(default_attn_meta: dict[str, Any], transformer_options: dict[str, Any]) -> dict[str, Any]:
    meta = dict(default_attn_meta)
    # Auto-detect `BlockSparseAttention` (`SparseAttnPatch`) if attached to `transformer_options`!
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


def patch_dinkster_model(
    model_patcher: Any,
    checkpoint_path: str | Path,
    *,
    lora_path: str | Path | None = None,
    lora_strength: float = 1.0,
    budget_gib: float = 24.0,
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
    """Clones a `dinkster-inference` or `ComfyUI` (`comfy`) `ModelPatcher` and routes execution
    through `dinkster-runtime` (`MiniMaxH3`, `LTXAV`, `UNetModel` + `AnimateDiff`, `Flux`, `WanModel`).
    """
    mm, pe, sh = _resolve_host_modules(model_patcher)

    owned_backend = backend if backend is not None else DinksterBackend(budget_gib=budget_gib)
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
            return engine.refine_text(text_states)

        diff_model.preprocess_text_embeds = _rust_preprocess_text_embeds

    patched._dinkster_runtime_engine = engine
    patched._dinkster_orig_preprocess = orig_preprocess

    run_state: dict[str, Any] = {"seq": 0, "single_cond_pair": False}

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
        # If a custom per-block Python ControlNet patch is attached, delegate to stock PyTorch prepare_sampling.
        if m_opts.get("transformer_options", {}).get("patches_replace", {}).get("dit"):
            return executor(model, noise_shape, conds, model_options=model_options, *args, **kwargs)

        # Track run sequence & single-cond-pair status for zero-sync static K_ctx/V_ctx hoisting on UNet & Wan!
        run_state["seq"] = _next_run_seq()
        if isinstance(conds, dict):
            run_state["single_cond_pair"] = all(
                len(v) <= 1 for v in conds.values() if isinstance(v, (list, tuple))
            )
        else:
            run_state["single_cond_pair"] = False

        if is_unet:
            engine.reset_step_state()

        # Wrap `IndexListContextHandler` on MiniMax H3 so `ContextWindowsManual` uses Rust Window-Fused streaming!
        ctx_h = m_opts.get("context_handler")
        if (
            not (is_ltx2 or is_unet or is_flux or is_wan)
            and ctx_h is not None
            and not isinstance(ctx_h, _RustWindowFusedContextHandler)
        ):
            ctx_h._step = 0
            m_opts["context_handler"] = _RustWindowFusedContextHandler(ctx_h)

        # Evict any lingering PyTorch CLIP/VAE models from VRAM, and load ONLY auxiliary cond models
        # (keeping the PyTorch UNet/DiT shell at 0 MB GPU VRAM!).
        mm.free_memory(1 << 40, model.load_device)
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

        # Pre-refine / pre-connect text conditioning BEFORE loading all DiT blocks into VMM so transient
        # connector/refiner VMM buffers (1.0-1.6 GiB) run when VMM usage is 0 MiB and never collide with
        # full 50/50 or 48/48 DiT block residency under a 24 GiB budget!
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
                wm = None
                cur_ch = m_opts.get("context_handler")
                if cur_ch is not None and hasattr(cur_ch, "context_length"):
                    wm = {
                        "context_length": int(cur_ch.context_length),
                        "context_overlap": int(cur_ch.context_overlap),
                    }
                eff_t = min(vt, wm["context_length"] + 1) if wm else vt
                est_s = ((eff_t * ((oh + 1) // 2) * ((ow + 1) // 2) + at + 8192 + 127) // 128) * 128
                engine._ensure_loaded(
                    req_s_len=est_s,
                    req_embed_rows=est_s,
                    req_t_slots=12,
                    window_meta=wm,
                    vid_t=vt,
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
            return executor(x, timesteps, context, y, control, t_opts, **kwargs)
        cou = tuple(int(v) for v in (t_opts.get("cond_or_uncond") or ()))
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
            return executor(x, timestep, context, y, guidance, ref_latents, control, t_opts, **kwargs)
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
            return executor(x, timestep, context, clip_fea, time_dim_concat, t_opts, **kwargs)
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
        if t_opts.get("patches_replace", {}).get("dit"):
            return executor(
                x,
                timestep,
                context,
                t_opts,
                minimax_payload=minimax_payload,
                denoise_mask=denoise_mask,
                audio_denoise_mask=audio_denoise_mask,
                **kwargs,
            )

        sigma = float(timestep.flatten()[0].item()) / 1000.0
        win_pair = t_opts.get("_dinkster_window_meta")
        if win_pair is not None:
            win_meta, step_idx = win_pair
        else:
            win_meta, step_idx = None, 0

        attn_meta = _extract_attn_meta(default_attn_meta, t_opts)
        return engine.forward_velocity(
            video_x=x[0],
            audio_x=x[1] if len(x) > 1 else None,
            context_bf16=context,
            sigma=sigma,
            step_idx=step_idx,
            payload=minimax_payload,
            denoise_mask=denoise_mask,
            audio_denoise_mask=audio_denoise_mask,
            attn_meta=attn_meta,
            window_meta=win_meta,
        )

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
            return executor(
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
        v_sigma = float(v_ts_t.flatten()[0].item())
        a_sigma = float(a_ts_t.flatten()[0].item()) if a_ts_t is not None else v_sigma
        attn_meta = _extract_attn_meta(default_attn_meta, t_opts)
        vx = x[0] if isinstance(x, (list, tuple)) else x
        ax = x[1] if isinstance(x, (list, tuple)) and len(x) > 1 else None
        return engine.forward_velocity(
            video_x=vx,
            audio_x=ax,
            context_bf16=context,
            v_sigma=v_sigma,
            a_sigma=a_sigma,
            frame_rate=float(frame_rate),
            attn_meta=attn_meta,
        )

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
    budget_gib: float = 24.0,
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
