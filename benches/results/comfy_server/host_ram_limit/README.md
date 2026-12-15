# MiniMax-H3 whole workflow with host memory limited to 30 GiB

Stock template workflow through the ComfyUI server (`client.py`), int8 checkpoint, 6 steps,
15 GiB of device memory left, two prompts a server, model files out of the file cache before
each server starts. The limit is a cgroup: the client and its server run under
`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`. RipperPC (503 GiB of host
memory, RTX PRO 6000). Three fresh servers a side in the order stock, runtime, runtime, stock,
stock, runtime; each cell is the lowest and highest of the three.

| Host memory | Side | First prompt | Second prompt | Steady step | Peak host memory not a mapped file |
| --- | --- | --- | --- | --- | --- |
| 30 GiB limit | stock ComfyUI | 32.8 - 33.8 s | 20.9 - 21.3 s | 2325 - 2411 ms | 13.0 GiB |
| 30 GiB limit | runtime `37f562a` | 32.6 - 32.9 s | 18.7 - 19.0 s | 2269 - 2305 ms | 26.5 GiB |
| no limit | stock ComfyUI | 33.3 - 34.5 s | 20.5 - 20.6 s | 2414 - 2417 ms | 13.7 GiB |
| no limit | runtime `37f562a` | 33.7 - 34.0 s | 18.9 - 19.0 s | 2301 - 2303 ms | 36.7 GiB |

Receipts: `host_ram_limit_30gib.json`, `host_ram_no_limit.json`. No allocation was refused
in any runtime run.

Under the limit the runtime's first prompt is within the range of stock ComfyUI's and its
second prompt and step are faster. Between the sampler's start and the end of the first step
the runtime takes 9.1 s against 7.8 s: stock ComfyUI reads the diffusion model while the
first step runs, and the runtime reads it whole first. The runtime makes that up before the
sampler starts and after it ends.

Without a limit the runtime's first prompt is 0.4 s behind stock ComfyUI's lowest and inside
its range. With `DK_LOAD_TRACE=1` a 2-step run shows the text encoder taking 2.3 s to leave
the device the first time: 1.8 s to make 13 GiB of page-locked host buffers and 0.5 s to copy
into them. Its later returns to the device come from those buffers.

## Before weights were read past the file cache

`f033aa7_host_ram_limit_30gib.json` and `f033aa7_host_ram_no_limit.json` are the same three
runs a side with the library built from `f033aa7`. Under the limit the runtime's first prompt
took 36.9 to 37.4 s against 32.7 to 33.6 s for stock ComfyUI, and 10.4 s against 7.7 to 7.8 s
between the sampler's start and the end of the first step. Without a limit it took 33.8 s
against 33.2 to 33.4 s, and its second prompt 18.3 to 18.4 s.

Three things changed between `f033aa7` and `37f562a`:

- Weights are read from the disk with direct reads and not copied out of the file's mapping.
  Under the limit the diffusion model's load read at 3.6 GiB/s through the mapping, from a
  disk that gives 6.5 GiB/s to direct reads.
- The two VAE decoders load at their first use. They were loaded before the text encoder,
  which pushed them off the device, and under the limit the decode read their files again.
  Without a limit this moves the first copy of the video VAE to host memory (0.6 s) from the
  first prompt to the second, which is why the second prompt is 0.6 s slower than at
  `f033aa7`; later prompts do not pay it.
- A file read ahead because the workflow names it waits while a load is reading, and the
  read-ahead that follows a load leaves alone a file whose bytes the load reads directly.

## Before the model about to load was counted

`e3e7df2_host_ram_limit_30gib.json` and `e3e7df2_host_ram_no_limit.json` are the same three
runs a side with the library built from `e3e7df2`. Under the limit the runtime's first prompt
took 42.9 to 44.0 s against 32.7 to 34.9 s for stock ComfyUI: the text encoder was copied to
host memory as it left the device (2.3 s), and the model then loaded with little file cache
left, which pushed that copy out again. From `f033aa7` a parked model keeps host copies only
while they fit beside the model about to load. Without a limit the runs at `e3e7df2` measured 33.8 to 33.9 s (runtime) and 33.5 to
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
