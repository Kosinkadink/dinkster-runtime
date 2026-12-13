"""ComfyUI nodes for measuring dinkster-runtime in the ComfyUI server.

Measurement tooling for `benches/comfy_server/`, not product nodes. The route node sits
between a model loader and its consumers; the rest of the workflow is the stock one.
`DINKSTER_RUNTIME_PYTHON` names the directory holding the `dinkster_runtime` package and
`DINKSTER_FFI_LIB` the built library.
"""
import os
import sys

import folder_paths


# Backends of the engines routed so far, for the pool statistics route below.
_BACKENDS = []


class DinksterRuntimeRoute:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",)},
            # `unet_name` alone names a file under diffusion_models; `folder` and `name`
            # name one under either model folder.
            "optional": {
                "unet_name": ("STRING", {"default": ""}),
                "folder": (["diffusion_models", "checkpoints"],),
                "name": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "route"
    CATEGORY = "benchmark"

    @classmethod
    def VALIDATE_INPUTS(cls, unet_name="", folder="diffusion_models", name=""):
        # ComfyUI validates a workflow before it runs any node, and this node runs after the
        # text encoder. The disk starts on the checkpoint here, while the encoder works.
        checkpoint = folder_paths.get_full_path(folder, name or unet_name)
        if checkpoint is None:
            return f"{name or unet_name} is not in {folder}"
        _runtime().read_file_ahead(checkpoint)
        return True

    def route(self, model, unet_name="", folder="diffusion_models", name=""):
        patch_dinkster_model = _runtime().patch_dinkster_model

        checkpoint = folder_paths.get_full_path_or_raise(folder, name or unet_name)
        patched, engine = patch_dinkster_model(model, checkpoint, attn_mode=os.environ.get("DINKSTER_ATTN_MODE", "flash"))
        # The engine lives as long as the patched model does.
        patched.model_options.setdefault("dinkster_runtime_engine", engine)
        _BACKENDS.append(engine.backend)
        return (patched,)


class DinksterRuntimeRouteTextEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",), "clip_name": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "route"
    CATEGORY = "benchmark"

    def route(self, clip, clip_name):
        _runtime()
        from dinkster_runtime.minimax_h3_comfy import route_minimax_h3_text_encoder

        checkpoint = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        routed = route_minimax_h3_text_encoder(clip, checkpoint)
        _BACKENDS.append(routed._dinkster_runtime_engine.backend)
        return (routed,)


class DinksterRuntimeRouteVae:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "vae_name": ("STRING", {"default": ""}), "kind": (["video", "audio"],)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "route"
    CATEGORY = "benchmark"

    def route(self, vae, vae_name, kind):
        _runtime()
        from dinkster_runtime import minimax_h3_comfy

        route = {"video": minimax_h3_comfy.route_minimax_h3_video_vae, "audio": minimax_h3_comfy.route_minimax_h3_audio_vae}[kind]
        routed = route(vae, folder_paths.get_full_path_or_raise("vae", vae_name))
        _BACKENDS.append(routed._dinkster_runtime_engine.backend)
        return (routed,)


class DinksterSaveLatentTensors:
    """Saves a latent's tensors for `benches/comfy_server/fidelity.py`. Unlike `SaveLatent` it
    takes a latent with several tensors, such as video with audio."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "filename": ("STRING", {"default": "latent.safetensors"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "benchmark"

    def save(self, samples, filename):
        from safetensors.torch import save_file

        latent = samples["samples"]
        tensors = latent.tensors if getattr(latent, "is_nested", False) else [latent]
        save_file(
            {f"tensor_{i}": t.detach().float().cpu().contiguous() for i, t in enumerate(tensors)},
            os.path.join(folder_paths.get_output_directory(), filename),
        )
        return {}




class DinksterSaveWorkflowTensors:
    """Saves a workflow's conditioning, decoded frames and decoded audio for
    `benches/comfy_server/pieces_fidelity.py`, in the file format of
    `DinksterSaveLatentTensors`: `tensor_0` the conditioning, `tensor_1` the frames,
    `tensor_2` the waveform."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "filename": ("STRING", {"default": "fidelity.safetensors"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "benchmark"

    def save(self, conditioning, images, audio, filename):
        from safetensors.torch import save_file

        tensors = [conditioning[0][0], images, audio["waveform"]]
        save_file(
            {f"tensor_{i}": t.detach().float().cpu().contiguous() for i, t in enumerate(tensors)},
            os.path.join(folder_paths.get_output_directory(), filename),
        )
        return {}


def _register_pool_stats_route():
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/dinkster_runtime/pool_stats")
    async def pool_stats(request):
        # One pool serves every backend on a device, so the last backend's view is the pool's.
        return web.json_response(_BACKENDS[-1].pool_stats() if _BACKENDS else None)


_register_pool_stats_route()


def _runtime():
    package_dir = os.environ.get("DINKSTER_RUNTIME_PYTHON")
    if package_dir and package_dir not in sys.path:
        sys.path.insert(0, package_dir)
    from dinkster_runtime import patcher

    return patcher


NODE_CLASS_MAPPINGS = {
    "DinksterRuntimeRoute": DinksterRuntimeRoute,
    "DinksterRuntimeRouteTextEncoder": DinksterRuntimeRouteTextEncoder,
    "DinksterRuntimeRouteVae": DinksterRuntimeRouteVae,
    "DinksterSaveLatentTensors": DinksterSaveLatentTensors,
    "DinksterSaveWorkflowTensors": DinksterSaveWorkflowTensors,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DinksterRuntimeRoute": "Route Model Through dinkster-runtime",
    "DinksterRuntimeRouteTextEncoder": "Route Text Encoder Through dinkster-runtime",
    "DinksterRuntimeRouteVae": "Route VAE Decode Through dinkster-runtime",
    "DinksterSaveLatentTensors": "Save Latent Tensors For Fidelity",
    "DinksterSaveWorkflowTensors": "Save Conditioning, Frames And Audio For Fidelity",
}
