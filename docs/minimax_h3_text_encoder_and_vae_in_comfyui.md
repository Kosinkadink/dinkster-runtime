# MiniMax-H3 Text Encoder and VAEs in ComfyUI, on the Memory System

The MiniMax-H3 diffusion model runs in ComfyUI through dinkster-runtime on the device
memory system (pool, weight arena, managed workspace). The text encoder and the two VAEs of
the same workflow still run in ComfyUI's own code and hold device memory the pool cannot
see. This document records how ComfyUI loads and calls them, what the runtime already has,
and what is missing, so that each of the three can be routed in place of ComfyUI's own
under the same rules as the diffusion model: no `VmmAllocation::alloc` in the model file,
no read of free or budgeted device memory, weights in an arena, everything else a
workspace.

References are to ComfyUI at `9088485` and dinkster-runtime at `6fcd475`.

## What the stock workflow calls

`benches/comfy_server/workflows/minimax_h3.json` has these nodes around the sampler:

| Node | ComfyUI object | Calls made on it |
|---|---|---|
| `CLIPLoader` (`type: minimax`) | `comfy.sd.CLIP` | built by `comfy/sd.py` near line 2155: `comfy.text_encoders.minimax.te(...)` and `MiniMaxH3Tokenizer` |
| `MiniMaxH3ImageToVideo` | the `CLIP`, the video `VAE` | `clip.tokenize(prompt, images=images)`, `clip.encode_from_tokens_scheduled(tokens)`, and `vae.encode(image)` for each keyframe (`comfy_extras/nodes_minimax_h3.py` lines 173 to 178) |
| `VAELoader` x2 | `comfy.sd.VAE` | `first_stage_model` is `MiniMaxH3VideoVAE` (`comfy/sd.py` line 1090) or `MiniMaxH3AudioVAE` (line 1140) |
| `VAEDecode` | the video `VAE` | `vae.decode(latent)` (`nodes.py` line 343) |
| `VAEDecodeAudio` | the audio `VAE` | `vae.decode(latent)` (`comfy_extras/nodes_audio.py`) |

The conditioning the text encoder returns is the hidden state after layer 50 with no final
norm, plus `minimax_token_tags` in the extra dict (`comfy/text_encoders/minimax.py` line
146), which `comfy/model_base.py` line 2300 passes to the diffusion model. With keyframes
the prompt carries vision blocks: `MiniMaxQwen3VL.preprocess_embed` runs the vision tower
(`self.visual`) and the tags mark those positions as video.

The sampler's latent is nested: one video tensor `[1, 24, T, H, W]` and one audio tensor
`[1, 32, 2, T_audio]`. Each decode node picks its own tensor.

## Where the wrapper takes over today

Only the diffusion model. `benches/comfy_server/custom_nodes/dinkster_route` puts
`DinksterRuntimeRoute` between `UNETLoader` and its consumers and calls
`patcher.patch_dinkster_model`, which builds a `DinksterH3Engine` and registers an
`_EngineResidencyModel` with ComfyUI's model management so that ComfyUI asks the engine to
park when it needs device memory. The text encoder and VAEs are ComfyUI modules loaded
through `comfy.model_management`.

## What the runtime already has

| Piece | Rust | FFI | Python | State against the memory system |
|---|---|---|---|---|
| Qwen3-VL encoder, text only | `crates/dinkster-models/src/qwen3_vl.rs`, `Qwen3VlEncoder` | `dk_qwen3vl_encoder_*`, park and resume included | `DinksterQwen3VlEncoder` in `patcher.py` | Blocks are a `BlockStreamer`; headroom is computed from `vram_budget_bytes()` (line 392); the workspace is `VmmAllocation::alloc` (line 435) |
| Video VAE decode | `minimax_video_vae.rs`, `decode_minimax_video_vae` | image decode only (`dk_minimax_image_vae_decode_f32`) | `decode_minimax_image_vae` | Loads the checkpoint on every call; head is `VmmAllocation::alloc` (line 705); reads `vram_budget_bytes()` (line 721); workspace is `VmmAllocation::alloc` (line 797); blocks are a `BlockStreamer` (line 839) |
| Audio VAE decode | `minimax_audio_vae.rs`, `decode_minimax_audio_vae` | none | none | Loads the checkpoint on every call; weights and workspace are both `VmmAllocation::alloc` (lines 204, 227) |

## What is missing

1. The vision tower of the encoder. `Qwen3VlEncoder::encode` takes token ids and tags only,
   so a prompt with keyframes cannot be encoded. The stock workflow as measured has no
   keyframes; the template it comes from (`Image to Video (MiniMax H3)`) does.
2. Video VAE encode, for keyframes: `minimax_video_vae.rs` skips `encoder.*` at load.
3. Engines that live across prompts for the two VAEs. Both decode functions open the
   checkpoint, pack, decode and drop everything, so nothing can give way or be parked.
4. FFI and Python for video and audio decode.
5. Objects ComfyUI accepts in place of `comfy.sd.CLIP` and `comfy.sd.VAE`, registered with
   its model management the way `_EngineResidencyModel` is, so that the three and the
   diffusion model give way to each other through one pool.

## Order of work

Each step ends with a fidelity comparison against ComfyUI's own output for that piece and
the pool checks of `benches/comfy_server/memory_system_test.py`.

1. Text encoder, text-only prompts: arena for the blocks without a headroom figure,
   `ManagedWorkspace` for the workspace, then a `CLIP` stand-in whose
   `encode_from_tokens_scheduled` returns the same conditioning and `minimax_token_tags`.
   ComfyUI's tokenizer stays: it is host code and holds no device memory.
2. Audio VAE decode: a persistent engine with its weights in an arena and a workspace, FFI,
   and a `VAE` stand-in for `VAEDecodeAudio`.
3. Video VAE decode: the same, with the head in an arena like the diffusion model's.
4. Vision tower and video VAE encode, so the template with keyframes runs end to end.
5. The memory system test grows from the diffusion model to the whole workflow: nothing
   unclassified, nothing refused, and no ComfyUI module of this workflow holding device
   memory outside the pool while the runtime's pieces run.

Until step 4 a prompt with keyframes keeps ComfyUI's encoder and video VAE encode; that is
stated by the stand-ins when it happens, not silently.
