"""MiniMax-H3's text encoder and VAE decoders in ComfyUI, run by dinkster-runtime in place
of ComfyUI's own.

`route_minimax_h3_text_encoder` returns an object ComfyUI's nodes use as a `comfy.sd.CLIP`.
ComfyUI's tokenizer is kept: it is host code and holds no device memory. The encoder's
weights and workspace come from the device memory pool, and the encoder is entered in
ComfyUI's list of loaded models so that ComfyUI can ask it to give memory back.

A prompt with pictures or video needs the encoder's vision tower, which the runtime does not
have yet. Such a prompt is encoded by ComfyUI's own encoder, and that is logged each time.

`route_minimax_h3_audio_vae` and `route_minimax_h3_video_vae` return objects ComfyUI's nodes
use as a `comfy.sd.VAE` whose `decode` is the runtime's. Encoding and tiled decoding stay
ComfyUI's.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .patcher import (
    DinksterBackend,
    DinksterMiniMaxAudioVaeDecoder,
    DinksterMiniMaxVideoVaeDecoder,
    DinksterQwen3VlEncoder,
    _comfy_engine_residency,
    _host_model_reclaimer,
    read_file_ahead,
)

# The key ComfyUI's MiniMax-H3 tokenizer puts its tokens under.
TOKEN_KEY = "qwen3vl_32b"
# Tag of a text position for the diffusion model's AdaLN; vision positions are 0.
TEXT_TAG = 1


class _RuntimeEncoder:
    """The encoder with what ComfyUI's model management asks of an engine."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self.backend = backend
        self.encoder = DinksterQwen3VlEncoder(backend, checkpoint_path)
        self.is_parked = False

    def encode(self, token_ids: list[int]) -> Any:
        self.is_parked = False
        return self.encoder.encode(token_ids, [TEXT_TAG] * len(token_ids))

    def park_to_host(self) -> int:
        freed = self.encoder.park_to_host()
        self.is_parked = True
        return freed


class _CondStageModel:
    """Stands where ComfyUI expects the text encoder's torch module."""

    def __init__(self, engine: _RuntimeEncoder, comfy_cond_stage_model: Any) -> None:
        self._engine = engine
        self._comfy = comfy_cond_stage_model

    def reset_clip_options(self) -> None:
        self._comfy.reset_clip_options()

    def set_clip_options(self, options: dict[str, Any]) -> None:
        self._comfy.set_clip_options(options)

    def encode_token_weights(self, token_weight_pairs: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
        import torch

        sections = token_weight_pairs[TOKEN_KEY]
        # The MiniMax-H3 tokenizer returns one section and no weights.
        if len(sections) != 1:
            raise ValueError(f"MiniMax-H3 prompt has {len(sections)} token sections, expected 1")
        token_ids = [int(entry[0]) for entry in sections[0]]
        hidden = self._engine.encode(token_ids)
        tags = torch.full((len(token_ids),), TEXT_TAG, dtype=torch.long)
        return hidden.unsqueeze(0), None, {"minimax_token_tags": tags}


def _has_vision(tokens: dict[str, Any]) -> bool:
    return any(isinstance(entry[0], dict) for section in tokens.get(TOKEN_KEY, []) for entry in section)


def route_minimax_h3_text_encoder(
    clip: Any,
    checkpoint_path: str | Path,
    *,
    backend: DinksterBackend | None = None,
) -> Any:
    """Returns a `comfy.sd.CLIP` whose text-only prompts are encoded by dinkster-runtime.

    `clip` is ComfyUI's own MiniMax-H3 `CLIP` for `checkpoint_path`: its tokenizer is used,
    and its encoder runs prompts that carry pictures or video.
    """
    import comfy.model_management as mm
    import comfy.sd

    read_file_ahead(checkpoint_path)
    load_device = clip.patcher.load_device
    offload_device = clip.patcher.offload_device
    if backend is None:
        backend = _device_backend(mm, load_device)
    engine = _RuntimeEncoder(backend, checkpoint_path)

    class RoutedClip(comfy.sd.CLIP):
        def clone(self, disable_dynamic: bool = False) -> Any:
            n = RoutedClip(no_init=True)
            n.__dict__.update(self.__dict__)
            n.tokenizer_metadata = self.tokenizer_metadata.copy()
            n.tokenizer_options = self.tokenizer_options.copy()
            return n

        def add_patches(self, patches: Any, strength_patch: float = 1.0, strength_model: float = 1.0) -> Any:
            raise NotImplementedError("a LoRA on the MiniMax-H3 text encoder is not supported through dinkster-runtime")

        def load_model(self, tokens: dict[str, Any] = {}) -> Any:
            # The encoder maps what it needs when it runs; ComfyUI only has to know it is
            # there, and to free what it holds for itself.
            residency = _comfy_engine_residency(mm, engine, load_device, offload_device)
            mm.free_memory(0, load_device, keep_loaded=[residency])
            return self.patcher

        def encode_from_tokens(self, tokens: dict[str, Any], return_pooled: Any = False, return_dict: bool = False) -> Any:
            if _has_vision(tokens):
                logging.info("dinkster-runtime: this MiniMax-H3 prompt carries pictures or video; ComfyUI's own text encoder runs it")
                return clip.encode_from_tokens(tokens, return_pooled=return_pooled, return_dict=return_dict)
            return super().encode_from_tokens(tokens, return_pooled=return_pooled, return_dict=return_dict)

    routed = RoutedClip(no_init=True)
    routed.patcher = clip.patcher
    routed.cond_stage_model = _CondStageModel(engine, clip.cond_stage_model)
    routed.tokenizer = clip.tokenizer
    routed.tokenizer_metadata = clip.tokenizer_metadata.copy()
    routed.layer_idx = None
    routed.tokenizer_options = clip.tokenizer_options.copy()
    routed.use_clip_schedule = False
    routed.apply_hooks_to_conds = None
    routed._dinkster_runtime_engine = engine
    return routed


def _device_backend(mm: Any, device: Any) -> DinksterBackend:
    """A backend whose budget is the whole card and which asks ComfyUI for memory when the
    device refuses it."""
    import torch

    backend = DinksterBackend(budget_gib=torch.cuda.mem_get_info(device)[1] / (1024**3))
    backend.set_host_reclaimer(_host_model_reclaimer(mm))
    return backend


def _route_vae_decode(mm: Any, vae: Any, decoder: Any) -> Any:
    """A `comfy.sd.VAE` like `vae` whose `decode` runs `decoder`, one latent of the batch at a
    time, and returns what ComfyUI's own decode returns."""
    import copy

    import torch

    def decode(samples_in: Any, vae_options: dict[str, Any] = {}) -> Any:
        # The decoder maps what it needs when it runs; ComfyUI only has to know it is there.
        _comfy_engine_residency(mm, decoder, vae.device, vae.patcher.offload_device)
        outs = [decoder.decode(samples_in[i:i + 1]) for i in range(samples_in.shape[0])]
        return torch.cat(outs, dim=0).to(device=vae.output_device, dtype=vae.vae_output_dtype())

    routed = copy.copy(vae)
    routed.decode = decode
    routed._dinkster_runtime_engine = decoder
    return routed


def route_minimax_h3_audio_vae(
    vae: Any,
    checkpoint_path: str | Path,
    *,
    backend: DinksterBackend | None = None,
) -> Any:
    """Returns a `comfy.sd.VAE` like `vae`, ComfyUI's own MiniMax-H3 audio VAE for
    `checkpoint_path`, whose `decode` is run by dinkster-runtime: `[B, 32, 2, T]` to
    `[B, 800 * T, 2]`."""
    import comfy.model_management as mm

    if backend is None:
        backend = _device_backend(mm, vae.device)
    return _route_vae_decode(mm, vae, DinksterMiniMaxAudioVaeDecoder(backend, checkpoint_path))


def route_minimax_h3_video_vae(
    vae: Any,
    checkpoint_path: str | Path,
    *,
    backend: DinksterBackend | None = None,
) -> Any:
    """Returns a `comfy.sd.VAE` like `vae`, ComfyUI's own MiniMax-H3 video VAE for
    `checkpoint_path`, whose `decode` is run by dinkster-runtime: `[B, 24, T, H, W]` to
    `[B, frames, 16 * H, 16 * W, 3]`. Encoding keyframes stays ComfyUI's."""
    import comfy.model_management as mm

    read_file_ahead(checkpoint_path)
    if backend is None:
        backend = _device_backend(mm, vae.device)
    return _route_vae_decode(mm, vae, DinksterMiniMaxVideoVaeDecoder(backend, checkpoint_path))
