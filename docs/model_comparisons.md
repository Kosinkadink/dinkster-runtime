# Model comparisons

Keep one entry per observed difference here when implementing a model. Record the workflow, revisions, precision, first differing operation, control, visible or audible effect, and where to change the behavior. Link the evidence. Separate a measured cause from a hypothesis. Update the entry when a decision changes.

## Output differences against ComfyUI

Compare prompt adherence, conditioning, quality and reproducibility. Exact pixels across different implementations are not required. Always compare the same native build across memory placements separately. Investigate placement-dependent changes before accepting a port.

### MiniMax H3: FP32 projections change cut timing

[20-step int8 workflow](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8076266365), runtime `0abbbd4d`, ComfyUI `3c786618`, one RTX PRO 6000. Seed 1064 keeps the same shots and cuts. Seed 1065 keeps the subjects and order but changes framing and cuts to the statue at frame 26 instead of 39. Both systems repeated their own changed-prompt outputs exactly from a fresh start. The clip is 56 frames at 24 fps, shorter than the requested five seconds. It cannot establish full timeline adherence.

[Controlled rounding](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8085260774) held noise, sigmas and BF16-rounded stock conditioning fixed. Rounding weights and biases to BF16 reduced the initial relative video prediction error from 17.5% to 4.0% and moved the cut to frame 38. Weights alone gave 7.0% and frame 38. Audio still differed by 12.6% with both rounded; this does not measure audible quality. The recorded visual difference is acceptable. No speed or quality advantage from rounding was established.

To revisit, compare the `time_embedder` reads and FP32 `video_patch_proj`, `audio_patch_proj`, and `final_layer` output projections in [minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs). Use the diagnostic controls, not a global reader cast. Prefer closer agreement if quality and speed hold. The [four-step LoRA difference](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8050912109) is separate: compare merged weights before attributing it to rounding.

### Wan, Qwen-Image and Flux: repeatability has two baselines

- [Wan 2.2 TI2V 5B](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8059324682): 121-frame native videos matched byte for byte across full and 7 GiB runs. The two comparisons against stock measured 17.29 and 23.53 dB. For smaller budgets, compare rolling decode against full decode for seams, motion, temporal history and peak allocations. The 6 and 4 GiB failures affected both systems on an earlier build.
- [Qwen-Image](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8053008687): stock composition preserved. Keeping the first and last projections at full precision reduced one-step latent distance from 10.5% to 5.5% at 2.82 s/step. Check projection precision before changing the sampler. [Encoder restoration](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8054963607) is a separate performance problem.
- [Flux.1 dev](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-8085988222): each backend reproduced its own RGB hashes for both prompts, but the two backends differed. No specific numerical cause established by the timing series.

## Model port checklist

1. Run the ordinary workflow against stock. Match inputs, checkpoint, seed, settings, hardware and cache preparation. Record actual compute precision, not just file dtype. Inspect outputs and exercise changed conditioning.
2. Use shared memory ownership, admission and streaming. Verify resident, block and operation paths where applicable, and account for optional host copies separately from required memory. Check that changing placement preserves outputs.
3. Compare cold and changed-prompt wall time, node boundaries, first step, steady steps and peak memory. Investigate repeatable losses even inside overall tolerances. Distinguish storage reads, hashing, packing, transfer, waits and compute on the critical path. A fix needs a matched before/after and output check.
4. Finish applicable multi-GPU support through shared interfaces. Verify actual placement, transfers, output, speed and fallback in a normal workflow. Record why any strategy does not apply. An example binary alone does not establish workflow support.

## Capacity and speed are different tests

The [MiniMax measurements](../benches/results/comfy_server/minimax_h3_item3_multigpu_modes.json) cover contiguous block ranges (25/25 and 34/16), text encoder tensor and pipeline splitting, Ring and Ulysses. A block split transfers activations between stages. Replicas running CFG or windows do not prove the weights were partitioned. Compare against both a constrained card and a fully resident card, and report whether peer transfers were available.

For language models compare single-stream prefill and decode separately with llama.cpp at matching precision, prompt length and generation length. Reserve concurrent throughput comparisons for a matched multi-stream workload with vLLM. [Two-GPU Qwen3](../benches/results/v7_multigpu_stage2/v7_stage2_multigpu_summary.json) accelerated 8B decode with tensor parallelism but slowed prefill. [CPU plus GPU execution](../benches/results/cpu_backend/hybrid_llm_gate_qwen3_06b_bf16.json) ran 14 layers on each processor. That differs from streaming CPU-held weights to a GPU for computation.
