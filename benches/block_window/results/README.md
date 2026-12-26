# One run of the block window matrix

- Build: `block-window-prototype-2374` at 480f486, release. The cut chooser was replaced
  after this run; it gives the cut recorded in every row here, recomputed from the block
  sizes the probes report.
- Devices: two NVIDIA RTX PRO 6000 Blackwell Workstation Edition (97887 MiB each, driver
  595.99.02) with direct peer access, claimed alone. Limits are the budgets given to the
  backends, not the cards' capacity.
- Flux.1 dev, 1024 x 1024 (latent 128 x 128), 4 steps, limit 13 GiB a device, reserve
  1.5 GiB, uneven pair 10 + 16, guidance scale 2.0 for the `_cfg` rows, adapter
  `uso-flux1-dit-lora-v1.safetensors` as hooks with 0.5 GiB more limit and reserve.
- MiniMax-H3 `minimax_h3_ref2va_int8_convrot`, 1280 x 720, 17 latent frames, 93 audio
  latents, text-only conditioning, 4 steps, limit 13 GiB a device, reserve 3.5 GiB, uneven
  pair 11 + 15, guidance scale 3.0, adapter
  `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` as hooks with 2 GiB more
  limit and reserve.

`flux/` and `minimax_h3/` hold the record of every row; `tables.md` is `table.py` over
both.

## What the run shows

- Every pipeline row gives the bytes of its one-device reference: plain, with adapter
  hooks and with two predictions a step, over the peer link and through host memory, with
  even and uneven limits either way round, and after the cut moved and moved back.
- Each device holds its window's blocks whole and no weight ring, over one host copy.
- Flux.1 has 22.3 GiB of blocks and a step of 0.22 s. One device at 13 GiB streams half
  the model every step and takes 1.92 times the reference; two devices at 13 GiB take
  1.02 times.
- MiniMax-H3 has 18.0 GiB of blocks and a step of 1.9 s. One device at 13 GiB streams
  half the model for 2 percent more time, so the pipeline has nothing to win there.
- With two predictions a step, one whole model per device is the faster split when
  streaming is cheap (MiniMax-H3) and the overlapped pipeline is when it is not (Flux.1).
- The route through host memory copies through a pageable buffer and costs about 105 ms
  for the 163 MiB of MiniMax-H3 hidden state, against 7 ms between peers.

- The LLM pipeline copies between its stages with the same `copy_between_stages`. After
  the move, `hybrid_llm_gate` passed on one of the devices: Qwen3 0.6B with 14 layers on
  the CPU backend and 14 on the device gives the whole model's tokens.

## Not covered

- Devices without peer access were not available. `pipeline_host` is the route with no
  clique; a clique over devices without peer access copies through page-locked memory and
  was not run.
- Controls, reference tokens, context windows, merged adapters and the sequence split are
  refused under a window; the refusal of merged adapters was not run on hardware.
- The sampler is the example's Euler loop, and MiniMax-H3 ran without reference images.
- The overlap of two predictions is the example's; `run_block_pipeline` runs one
  prediction at a time.
