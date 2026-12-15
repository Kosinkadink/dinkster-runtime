# MiniMax-H3 whole workflow with host memory limited to 30 GiB

Stock template workflow through the ComfyUI server (`client.py`), int8 checkpoint, 6 steps,
15 GiB of device memory left, two prompts a server, model files out of the file cache before
each server starts. The limit is a cgroup: the client and its server run under
`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`. RipperPC (503 GiB of host
memory, RTX PRO 6000). Three fresh servers a side in the order stock, runtime, runtime, stock,
stock, runtime; each cell is the lowest and highest of the three.

| Host memory | Side | First prompt | Second prompt | Steady step | Peak host memory not a mapped file |
| --- | --- | --- | --- | --- | --- |
| 30 GiB limit | stock ComfyUI | 32.7 - 33.6 s | 20.8 - 21.3 s | 2323 - 2399 ms | 13.0 GiB |
| 30 GiB limit | runtime `f033aa7` | 36.9 - 37.4 s | 18.1 - 19.1 s | 2267 - 2312 ms | 24.2 - 24.8 GiB |
| no limit | stock ComfyUI | 33.2 - 33.4 s | 20.4 s | 2409 - 2414 ms | 13.7 GiB |
| no limit | runtime `f033aa7` | 33.8 s | 18.3 - 18.4 s | 2307 - 2308 ms | 36.8 GiB |

Receipts: `host_ram_limit_30gib.json`, `host_ram_no_limit.json`. No allocation was refused
in any runtime run.

Under the limit the runtime's second prompt and step are faster than stock ComfyUI's and its
first prompt is 3.3 to 4.7 s slower. Between the sampler's start and the end of the first
step the runtime takes 10.4 s against 7.7 to 7.8 s. Without a limit the first prompts are
within 0.6 s of each other.

## Before the model about to load was counted

`e3e7df2_host_ram_limit_30gib.json` and `e3e7df2_host_ram_no_limit.json` are the same three
runs a side with the library built from `e3e7df2`. Under the limit the runtime's first prompt
took 42.9 to 44.0 s against 32.7 to 34.9 s for stock ComfyUI: the text encoder was copied to
host memory as it left the device (2.3 s), and the model then loaded with little file cache
left, which pushed that copy out again. From `f033aa7` a parked model keeps host copies only
while they fit beside the model about to load, and the text encoder leaves the device in
0.1 s. Without a limit the runs at `e3e7df2` measured 33.8 to 33.9 s (runtime) and 33.5 to
33.7 s (stock ComfyUI).

## Before host memory could be taken back

`before_host_ram_limit_30gib_one_run.json` is one run a side under the same limit with the
library built from `6753109` (the receipt names `62ee5fa`; the load hang fix was in the
working tree and not yet committed). Runtime: first prompt 46.0 s, second prompt 44.4 s. The
second prompt encoded the text again (14.0 s), because ComfyUI dropped its cached conditioning
when available memory fell under its cache headroom and could not take memory from the
runtime.

`disk_reads.json` holds what the server read from disk in 2-step runs. Under the limit the
runtime at `6753109` read 152.4 GiB over two prompts for 39.5 GiB of model files; at
`e3e7df2` it reads 44.1 GiB, and stock ComfyUI 39.7 GiB.
