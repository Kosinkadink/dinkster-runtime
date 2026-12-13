# MiniMax-H3: the cost of a LoRA applied beside the weights

The released 8-step turbo LoRA (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`,
sha256 in each receipt) at strength 1.0, on the int8 checkpoint, through `client.py --lora`.
The runtime applies it beside the weights through its adapter hooks; stock ComfyUI merges it
into the weights. One run per level and side, GPU 2 (RTX PRO 6000 Blackwell). Step time is the
median steady step; peak is the device peak.

The LoRA's adapter matrices are 1,956,118,528 bytes (1.82 GiB): 416 BF16 tensors of rank 128
and 384 (200 linear sites across the 50 transformer blocks and 8 linear sites in the token
refiner).

| Memory left | Side | Without LoRA | With LoRA | Step cost | Peak without | Peak with |
| --- | --- | --- | --- | --- | --- | --- |
| Whole card (94.96 GiB) | stock ComfyUI | 2616 ms | 2535 ms | -81 ms | 40.32 GiB | 40.32 GiB |
| Whole card (94.96 GiB) | runtime | 2512 ms | 2744 ms | +232 ms | 43.95 GiB | 45.82 GiB |
| 8 GiB | stock ComfyUI | 2631 ms | 2901 ms | +270 ms | 7.93 GiB | 7.93 GiB |
| 8 GiB | runtime | 2541 ms | 2803 ms | +262 ms | 7.93 GiB | 7.91 GiB |
| 3.2 GiB | stock ComfyUI | 2601 ms | 2991 ms | +390 ms | 3.16 GiB | 3.16 GiB |
| 3.2 GiB | runtime | 2525 ms | 2908 ms | +383 ms | 3.16 GiB | 3.16 GiB |

3.2 GiB is the lowest level stock ComfyUI finishes with the LoRA, to 0.1 GiB: at 3.1 GiB it
runs out of memory in the sampler (`probe_3.1_lora_logs`). Without the LoRA it finishes at
3.1 GiB. At 3.2 GiB with the LoRA (`lowest_3.2_lora.json`, built from `f090907`), the runtime
streams the adapter matrices four sites at a time through their arena's operation ring beside
the model's own weight arena and finishes at 2908 ms per steady step against stock ComfyUI's
2991 ms (`runtime faster`, 0 refused pool requests, 0 driver memory calls during steady
sampling).

## Host memory and first-step cost (in-memory parallel LoRA packing, `f090907`)

ComfyUI's live LoRA tensors are packed directly from memory into the adapter weight arena in
parallel across sites (no temporary `.safetensors` file and no intermediate `blob_vec`), and
read-only file-backed LoRA mapping pages confirmed via `/proc/self/maps` are released with
`MADV_DONTNEED` once packed (`trace_whole_no_lora.json`, `trace_whole_lora.json`,
`trace_whole_no_lora.rss`, `trace_whole_lora.rss`):

| Metric (whole card, cold file cache) | Without LoRA | With 1.82 GiB turbo LoRA | Delta |
| --- | --- | --- | --- |
| `sampler_start_to_first_step_s` (prompt 1) | 4.28 s | 4.94 s | +0.66 s (was +4.39 s) |
| `sampler_start_to_first_step_s` (prompt 2) | 2.50 s | 2.69 s | +0.19 s |
| Steady sampler `RssAnon` | 4.01 GiB | 5.93 GiB | +1.91 GiB (one host arena copy) |
| Steady sampler `RssFile` | 2.12 GiB | 2.12 GiB | +0.00 GiB (was +1.82 GiB) |
| Peak total host RSS | 8.21 GiB | 9.85 GiB | +1.64 GiB (was +2.71 GiB) |

Receipts: `whole_lora.json`, `whole_no_lora.json`, `8_lora.json`, `8_no_lora.json`,
`lowest_3.2_lora.json`, `lowest_3.2_no_lora.json`, `probe_3.2_lora.json`,
`trace_whole_lora.json`, `trace_whole_no_lora.json`, `trace_whole_lora.rss`,
`trace_whole_no_lora.rss`, each with its server logs.
