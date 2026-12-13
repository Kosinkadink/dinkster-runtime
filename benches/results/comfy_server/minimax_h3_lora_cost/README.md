# MiniMax-H3: the cost of a LoRA applied beside the weights

The released 8-step turbo LoRA (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`,
sha256 in each receipt) at strength 1.0, on the int8 checkpoint, through `client.py --lora`.
The runtime applies it beside the weights through its adapter hooks; stock ComfyUI merges it
into the weights. One run per level and side, GPU 2 (RTX PRO 6000 Blackwell), the runtime
library built from 13ad1ba. Step time is the median steady step; peak is the device peak.

The LoRA's adapter matrices are 1,956,118,528 bytes (1.82 GiB): 416 BF16 tensors of rank 128
and 384.

| Memory left | Side | Without LoRA | With LoRA | Step cost | Peak without | Peak with |
| --- | --- | --- | --- | --- | --- | --- |
| Whole card (94.96 GiB) | stock ComfyUI | 2616 ms | 2535 ms | -81 ms | 40.32 GiB | 40.32 GiB |
| Whole card (94.96 GiB) | runtime | 2512 ms | 2744 ms | +232 ms | 43.95 GiB | 45.82 GiB |
| 8 GiB | stock ComfyUI | 2631 ms | 2901 ms | +270 ms | 7.93 GiB | 7.93 GiB |
| 8 GiB | runtime | 2541 ms | 2803 ms | +262 ms | 7.93 GiB | 7.91 GiB |
| 3.2 GiB | stock ComfyUI | 2601 ms | 2985 ms | +384 ms | 3.16 GiB | 3.16 GiB |
| 3.2 GiB | runtime | 2525 ms | fails | - | 3.16 GiB | - |

3.2 GiB is the lowest level stock ComfyUI finishes with the LoRA, to 0.1 GiB: at 3.1 GiB it
runs out of memory in the sampler (`probe_3.1_lora_logs`). Without the LoRA it finishes at
3.1 GiB.

At 3.2 GiB the runtime with the LoRA stops before the first step: the adapters' arena found
0 MiB to plan in and needed 1824 MiB to hold them as one block (`lowest_3.2_lora_logs`). The
model's own arena had planned in what was left before the adapters placed theirs.

Receipts: `whole_lora.json`, `whole_no_lora.json`, `8_lora.json`, `8_no_lora.json`,
`probe_3.2_lora.json` (stock ComfyUI with the LoRA at 3.2 GiB), `lowest_3.2_no_lora.json`,
each with its server logs.
