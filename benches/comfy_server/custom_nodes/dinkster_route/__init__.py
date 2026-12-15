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
                "lora_merge_mode": (["bypass", "on_arrival", "merged_host"], {"default": "bypass"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "route"
    CATEGORY = "benchmark"

    @classmethod
    def VALIDATE_INPUTS(cls, unet_name="", folder="diffusion_models", name="", lora_merge_mode="bypass"):
        # ComfyUI validates a workflow before it runs any node, and this node runs after the
        # text encoder. The disk starts on the checkpoint here, while the encoder works.
        checkpoint = folder_paths.get_full_path(folder, name or unet_name)
        if checkpoint is None:
            return f"{name or unet_name} is not in {folder}"
        _runtime().read_file_ahead(checkpoint)
        return True

    def route(self, model, unet_name="", folder="diffusion_models", name="", lora_merge_mode="bypass"):
        patch_dinkster_model = _runtime().patch_dinkster_model

        checkpoint = folder_paths.get_full_path_or_raise(folder, name or unet_name)
        eff_merge = os.environ.get("DINKSTER_LORA_MERGE_MODE") or lora_merge_mode or "bypass"
        patched, engine = patch_dinkster_model(
            model,
            checkpoint,
            attn_mode=os.environ.get("DINKSTER_ATTN_MODE", "flash"),
            lora_merge_mode=eff_merge,
        )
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
    `tensor_2` the waveform, and when the conditioning carries keyframes `tensor_3`, their
    latents one after another."""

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
        keyframes = conditioning[0][1].get("minimax_keyframes") or []
        if keyframes:
            import torch

            tensors.append(torch.cat([k["latent"].detach().float().cpu().reshape(-1) for k in keyframes]))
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
        if not _BACKENDS:
            return web.json_response(None)
        stats = dict(_BACKENDS[-1].pool_stats())
        if hasattr(_BACKENDS[-1], "memory_telemetry"):
            try:
                stats["wddm_memory_telemetry"] = _BACKENDS[-1].memory_telemetry()
            except Exception:
                stats["wddm_memory_telemetry"] = {}
        if hasattr(_BACKENDS[-1], "host_ram_pool_stats"):
            try:
                stats["host_ram_pool"] = _BACKENDS[-1].host_ram_pool_stats()
            except Exception:
                stats["host_ram_pool"] = {}
        try:
            import comfy.model_management as mm
            from dinkster_runtime.patcher import _EngineResidency

            non_rt = []
            vbar_bytes = 0
            for loaded in list(mm.current_loaded_models):
                m = getattr(loaded, "model", None)
                if m is not None and not isinstance(m, _EngineResidency):
                    inner = getattr(m, "model", m)
                    non_rt.append(type(inner).__name__)
                    for vbar in getattr(inner, "dynamic_vbars", {}).values():
                        vbar_bytes += int(vbar.loaded_size())
            stats["comfy_non_runtime_loaded_models"] = non_rt
            stats["comfy_model_vbar_loaded_bytes"] = vbar_bytes
        except Exception:
            stats["comfy_non_runtime_loaded_models"] = []
            stats["comfy_model_vbar_loaded_bytes"] = 0
        try:
            import comfy_aimdo.control

            stats["comfy_aimdo_vram_bytes"] = int(comfy_aimdo.control.get_total_vram_usage())
        except Exception:
            stats["comfy_aimdo_vram_bytes"] = 0
        return web.json_response(stats)

    @PromptServer.instance.routes.post("/dinkster_runtime/give_host_memory_back")
    async def give_host_memory_back(request):
        # Takes every model off the device, then asks the runtime for all the host memory its
        # weights hold. What is held afterwards are weights that cannot be read again.
        import comfy.model_management as mm

        if not _BACKENDS:
            return web.json_response(None)
        mm.unload_all_models()
        backend = _BACKENDS[-1]
        held = backend.host_ram_pool_stats()["held_host_bytes"]
        given_back = backend.release_host_ram(held)
        return web.json_response(
            {
                "held_host_bytes_parked": held,
                "given_back_bytes": given_back,
                "held_host_bytes_after": backend.host_ram_pool_stats()["held_host_bytes"],
            }
        )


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


def _trace_stock_memory(path: str) -> None:
    """Writes, every 50 ms, what stock ComfyUI holds on the device: comfy-aimdo's total, the
    model weights resident in its address ranges, the buffers weights pass through on
    their way to an operation, the memory its compiled model graphs own (activations), and
    PyTorch's own allocations. The total less the resident weights and the transit buffers
    is what ComfyUI holds beside the weights, the figure the runtime's workspace is compared
    with.

    A compiled model graph is read by the thread that owns it, when it closes a scope:
    another thread that held the graph could become the one that destroys it, outside the
    device context it was made in."""
    import threading
    import time

    import comfy.model_prefetch as prefetch

    graphs: dict[int, tuple[int, int]] = {}
    end_scope = prefetch.malloc_graph_end

    def end_scope_and_note() -> None:
        graph = prefetch.MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None:
            graphs[threading.get_ident()] = (graph.physical_bytes, graph.peak_used)
        end_scope()

    prefetch.malloc_graph_end = end_scope_and_note

    def run() -> None:
        import comfy.model_management as mm
        import comfy_aimdo.control
        import torch

        with open(path, "w", buffering=1) as out:
            out.write("t_s,aimdo_total,weights_resident,transit_buffers,graph_physical,graph_peak_used,torch_allocated,torch_reserved,models\n")
            while True:
                weights, names = 0, []
                try:
                    for loaded in list(mm.current_loaded_models):
                        patcher = loaded.model
                        if patcher is None:
                            continue
                        for vbar in getattr(patcher.model, "dynamic_vbars", {}).values():
                            size = vbar.loaded_size()
                            weights += size
                            names.append(f"{type(patcher.model).__name__}={size}")
                    loaded = patcher = None
                    transit = sum(b.size() for b in list(mm.STREAM_AIMDO_CAST_BUFFERS.values()))
                    noted = list(graphs.values())
                    out.write(f"{time.time():.3f},{comfy_aimdo.control.get_total_vram_usage()},{weights},{transit},"
                              f"{sum(g[0] for g in noted)},{sum(g[1] for g in noted)},"
                              f"{torch.cuda.memory_allocated()},{torch.cuda.memory_reserved()},{' '.join(names)}\n")
                except Exception as e:  # a model unloading mid-read; the next sample is whole
                    out.write(f"{time.time():.3f},error,{type(e).__name__}: {e}\n")
                time.sleep(0.05)

    threading.Thread(target=run, name="stock-memory-trace", daemon=True).start()


if os.environ.get("DINKSTER_BENCH_STOCK_MEMORY_TRACE"):
    _trace_stock_memory(os.environ["DINKSTER_BENCH_STOCK_MEMORY_TRACE"])
