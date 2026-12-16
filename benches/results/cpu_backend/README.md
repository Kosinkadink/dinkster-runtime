# CPU backend and hybrid CPU + GPU receipts

RipperPC: Threadripper PRO 5995WX (64 cores, AVX2 and FMA, no AVX-512), two RTX PRO 6000.
The gates and the two-GPU bench ran with the library built from `f3572c4`; the hybrid stage
gate ran from `c5918e0`, which changes only that gate's pass rule (it holds the 0.9999 floor
alone, where it also passed a CPU result no further from FP32 than 1.5 times CUDA's). Accuracy is cosine
similarity against an FP32 reference written in PyTorch from the published architecture
(`benches/qwen3_fp32_reference.py`, `benches/sd15_fp32_reference.py`,
`benches/minimax_h3_text_encoder_fp32_reference.py`); the floor is 0.9999.

| Receipt | Gate | Result |
| --- | --- | --- |
| `cpu_llm_gate_qwen3_06b_bf16.json` | `cpu_llm_gate` | passes: logits 0.999949, greedy tokens equal, 50 to 52 tokens/s, peak memory 1.08x the checkpoint |
| `cpu_llm_gate_qwen3_06b_q4_k_m.json` | `cpu_llm_gate` | fails the floor: logits 0.999871; greedy tokens equal, 48 to 49 tokens/s, peak memory 1.20x the checkpoint |
| `cpu_sd15_gate_dreamshaper_8.json` | `cpu_sd15_gate` | passes: CLIP-L 0.999967, UNet first step 0.999995, VAE decode 0.999996, image after 4 steps 0.999916 |
| `hybrid_stage_gate_minimax_h3.json` | `hybrid_stage_gate` | fails the floor: text encoder hidden states on a 256-token prompt 0.998635 on the CPU and 0.998128 on CUDA |
| `hybrid_llm_gate_qwen3_06b_bf16.json`, `hybrid_llm_gate_qwen3_06b_q4_k_m.json` | `hybrid_llm_gate` | pass (first 14 layers on the CPU, last 14 on CUDA): greedy tokens equal to the whole model on CUDA, 2056 bytes cross between host and device per token; 52 tokens/s BF16 and 118 tokens/s `Q4_K_M`, against 790 and 765 with every layer on CUDA |
| `bench_multigpu_two_gpus.json` | `dinkster-cli bench-multigpu` | Qwen3 tokens equal to one GPU in tensor-parallel and pipeline modes |
| `acceptance_whole_workflow_summary.json`, `acceptance_lora_merge_modes.json`, `acceptance_multigpu_modes.json` | the MiniMax-H3 acceptance tests with this branch's library | pass |

The two failures have one cause: activations are kept in BF16 between operations
(Kosinkadink/comfy-vibe-station#2609). `Q4_K_M` on CUDA is at the same distance from FP32
as on the CPU. For the MiniMax-H3 text encoder, PyTorch with BF16 activations is at 0.9961
on the same prompt, and at 0.9981 with the residual stream alone in FP32.
