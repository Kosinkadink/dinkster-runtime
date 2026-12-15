# MiniMax-H3 whole workflow with host memory limited to 30 GiB

Stock template workflow through the ComfyUI server (`client.py`), int8 checkpoint, 6 steps,
15 GiB of device memory left, two prompts a server, model files out of the file cache before
each server starts. The limit is a cgroup: the client and its server run under
`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`. RipperPC (503 GiB of host
memory, RTX PRO 6000). Three fresh servers a side in the order stock, runtime, runtime, stock,
stock, runtime; each cell is the lowest and highest of the three.

| Host memory | Side | First prompt | Second prompt | Steady step | Peak host memory not a mapped file |
| --- | --- | --- | --- | --- | --- |
| 30 GiB limit | stock ComfyUI | 32.7 - 34.9 s | 20.8 - 21.1 s | 2332 - 2411 ms | 13.0 - 13.1 GiB |
| 30 GiB limit | runtime `e3e7df2` | 42.9 - 44.0 s | 18.4 - 19.0 s | 2267 - 2303 ms | 30.0 GiB |
| no limit | stock ComfyUI | 33.5 - 33.7 s | 20.4 - 20.6 s | 2413 - 2419 ms | 13.7 GiB |
| no limit | runtime `e3e7df2` | 33.8 - 33.9 s | 18.4 s | 2314 - 2316 ms | 36.8 GiB |

Receipts: `host_ram_limit_30gib.json`, `host_ram_no_limit.json`. No allocation was refused
in any runtime run.

Under the limit the runtime's second prompt and step are faster than stock ComfyUI's and its
first prompt is 8 to 11 s slower. The first prompt's loss is between the sampler's start and
the first step (14.7 to 15.0 s against 7.8 to 8.3 s) and in the first VAE decode: the text
encoder is copied to host memory as it leaves the device, and the model then loads with
little file cache left. Without a limit the first prompts are equal.

## Before

`before_host_ram_limit_30gib_one_run.json` is one run a side under the same limit with the
library built from `6753109` (the receipt names `62ee5fa`; the load hang fix was in the
working tree and not yet committed). Runtime: first prompt 46.0 s, second prompt 44.4 s. The
second prompt encoded the text again (14.0 s), because ComfyUI dropped its cached conditioning
when available memory fell under its cache headroom and could not take memory from the
runtime.

`disk_reads.json` holds what the server read from disk in 2-step runs. Under the limit the
runtime at `6753109` read 152.4 GiB over two prompts for 39.5 GiB of model files; at
`e3e7df2` it reads 44.1 GiB, and stock ComfyUI 39.7 GiB.
