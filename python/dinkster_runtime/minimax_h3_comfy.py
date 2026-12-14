"""MiniMax-H3's text encoder and VAE decoders in ComfyUI, run by dinkster-runtime in place
of ComfyUI's own.

`route_minimax_h3_text_encoder` returns an object ComfyUI's nodes use as a `comfy.sd.CLIP`.
ComfyUI's tokenizer is kept: it is host code and holds no device memory. The encoder's
weights and workspace come from the device memory pool, and the encoder is entered in
ComfyUI's list of loaded models so that ComfyUI can ask it to give memory back.

A prompt with pictures or video frames runs the encoder's vision tower in the runtime too.
ComfyUI's host code resizes, normalizes and cuts each image into patches.

`route_minimax_h3_audio_vae` and `route_minimax_h3_video_vae` return objects ComfyUI's nodes
use as a `comfy.sd.VAE` whose `decode` is the runtime's, and for the video VAE the `encode`
of a single frame. Tiled decoding and the encoding of a clip stay ComfyUI's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .patcher import (
    DinksterBackend,
    DinksterMiniMaxAudioVaeDecoder,
    DinksterMiniMaxVideoVaeDecoder,
    DinksterQwen3VlEncoder,
    _comfy_engine_residency,
    read_file_ahead,
    shared_device_backend,
)

# The key ComfyUI's MiniMax-H3 tokenizer puts its tokens under.
TOKEN_KEY = "qwen3vl_32b"
# Tag of a text position for the diffusion model's AdaLN; vision positions are 0.
TEXT_TAG = 1
VISION_TAG = 0
# Stands at an image's positions in the token ids; the encoder reads the image's
# embeddings there instead.
PAD_TOKEN = 151643


class _RuntimeEncoder:
    """The encoder with what ComfyUI's model management asks of an engine."""

    def __init__(self, backend: DinksterBackend, checkpoint_path: str | Path) -> None:
        self.backend = backend
        self.encoder = DinksterQwen3VlEncoder(backend, checkpoint_path)
        self.is_parked = False

    def encode(self, token_ids: list[int], tags: list[int], images: list[tuple[int, int, int, Any]]) -> Any:
        self.is_parked = False
        if images:
            return self.encoder.encode_images(token_ids, tags, images)
        return self.encoder.encode(token_ids, tags)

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
        token_ids: list[int] = []
        images: list[tuple[int, int, int, Any]] = []
        for entry in sections[0]:
            token = entry[0]
            if isinstance(token, dict):
                patches, grid_h, grid_w = _image_patches(token)
                images.append((len(token_ids), grid_h, grid_w, patches))
                token_ids.extend([PAD_TOKEN] * (grid_h * grid_w // 4))
            else:
                token_ids.append(int(token))
        # An image is tagged as video together with the vision start and end tokens
        # around it, as comfy.text_encoders.minimax.token_tags_from_embeds_info tags it.
        tags = [TEXT_TAG] * len(token_ids)
        for index, grid_h, grid_w, _ in images:
            end = index + grid_h * grid_w // 4 + 1
            tags[max(0, index - 1):end] = [VISION_TAG] * (min(end, len(tags)) - max(0, index - 1))
        hidden = self._engine.encode(token_ids, tags, images)
        return hidden.unsqueeze(0), None, {"minimax_token_tags": torch.tensor(tags, dtype=torch.long)}


def _host_pkg(obj: Any = None) -> str:
    if obj is not None and type(obj).__module__.startswith("dinkster_inference"):
        return "dinkster_inference"
    import sys

    if "dinkster_inference" in sys.modules and "comfy" not in sys.modules:
        return "dinkster_inference"
    try:
        import importlib

        importlib.import_module("comfy.model_management")
        return "comfy"
    except ImportError:
        return "dinkster_inference"


def _image_patches(entry: dict[str, Any]) -> tuple[Any, int, int]:
    """The normalized patches of one image or frame pair of a prompt and its patch grid.

    Resizing, normalizing and cutting into patches is ComfyUI's own host code, so the
    vision tower is given exactly what ComfyUI's would be.
    """
    import importlib

    pkg = _host_pkg()
    minimax = importlib.import_module(f"{pkg}.text_encoders.minimax")
    qwen_vl = importlib.import_module(f"{pkg}.text_encoders.qwen_vl")

    if entry.get("type") != "image":
        raise ValueError(f"a MiniMax-H3 prompt entry of type {entry.get('type')!r} is not supported through dinkster-runtime")
    data = entry["data"].to(device="cpu")
    if entry.get("minimax_video_block", False):
        patches, grid = minimax.process_video_block(data)
    else:
        patches, grid = qwen_vl.process_qwen2vl_images(
            data, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
        )
    frames, grid_h, grid_w = (int(v) for v in grid[0])
    if frames != 1:
        raise ValueError(f"a MiniMax-H3 image of {frames} temporal patches is not supported through dinkster-runtime")
    return patches, grid_h, grid_w


def route_minimax_h3_text_encoder(
    clip: Any,
    checkpoint_path: str | Path,
    *,
    backend: DinksterBackend | None = None,
) -> Any:
    """Returns a `comfy.sd.CLIP` whose prompts are encoded by dinkster-runtime.

    `clip` is ComfyUI's own MiniMax-H3 `CLIP` for `checkpoint_path`; its tokenizer is used.
    """
    import importlib

    pkg = _host_pkg(clip)
    mm = importlib.import_module(f"{pkg}.model_management")
    sd_mod = importlib.import_module(f"{pkg}.sd")

    read_file_ahead(checkpoint_path)
    load_device = clip.patcher.load_device
    offload_device = clip.patcher.offload_device
    if backend is None:
        backend = _device_backend(mm, load_device)
    engine = _RuntimeEncoder(backend, checkpoint_path)
    # Entered in ComfyUI's list of loaded models as soon as its weights are on the device,
    # so that a model ComfyUI loads before the first prompt is encoded can ask for them.
    _comfy_engine_residency(mm, engine, load_device, offload_device)

    class RoutedClip(sd_mod.CLIP):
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
    """The shared whole-card backend for `device`, shared across every routed piece of the
    workflow so one pool, one library workspace, and one host reclaimer serve all of them."""
    return shared_device_backend(mm, device)


def _route_vae_decode(mm: Any, vae: Any, decoder: Any) -> Any:
    """A `comfy.sd.VAE` like `vae` whose `decode` runs `decoder`, one latent of the batch at a
    time, and returns what ComfyUI's own decode returns."""
    import copy

    import torch

    def decode(samples_in: Any, vae_options: dict[str, Any] = {}) -> Any:
        # The decoder maps what it needs when it runs; ComfyUI only has to know it is there.
        _comfy_engine_residency(mm, decoder, vae.device, vae.patcher.offload_device)
        outs = [decoder.decode(samples_in[i:i + 1]) for i in range(samples_in.shape[0])]
        res = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
        return res.to(device=vae.output_device, dtype=vae.vae_output_dtype())

    # The decoder's weights are on the device from the moment it is loaded, so ComfyUI has to
    # know of it from then on: it asks the models it knows of to give way when it loads one
    # of its own, and asks nothing of memory it cannot see.
    _comfy_engine_residency(mm, decoder, vae.device, vae.patcher.offload_device)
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
    import importlib

    mm = importlib.import_module(f"{_host_pkg(vae)}.model_management")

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
    `[B, frames, 16 * H, 16 * W, 3]`, and whose `encode` of a single frame, as a keyframe is
    encoded, is too. A clip of several frames is encoded by ComfyUI's own encoder, and that
    is logged each time."""
    import importlib
    import logging

    mm = importlib.import_module(f"{_host_pkg(vae)}.model_management")

    read_file_ahead(checkpoint_path)
    if backend is None:
        backend = _device_backend(mm, vae.device)
    engine = DinksterMiniMaxVideoVaeDecoder(backend, checkpoint_path)
    routed = _route_vae_decode(mm, vae, engine)

    def encode(pixel_samples: Any) -> Any:
        # `[frames, H, W, C]` in `[0, 1]`, cropped and scaled as comfy.sd.VAE.encode does.
        pixels = vae.vae_encode_crop_pixels(pixel_samples)
        if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[-1] != 3:
            logging.warning(
                "dinkster-runtime: MiniMax-H3 video VAE input of shape %s is not a single frame; ComfyUI's own encoder runs it",
                tuple(pixel_samples.shape),
            )
            return vae.encode(pixel_samples)
        _comfy_engine_residency(mm, engine, vae.device, vae.patcher.offload_device)
        frame = vae.process_input(pixels.movedim(-1, 1))[0]
        return engine.encode_frame(frame).to(device=vae.output_device, dtype=vae.vae_output_dtype())

    routed.encode = encode
    return routed
