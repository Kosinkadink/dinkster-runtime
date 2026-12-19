# MiniMax-H3 whole workflow with host memory limited to 30 GiB

Stock template workflow through the ComfyUI server (`client.py`), int8 checkpoint, 6 steps,
15 GiB of device memory left, two prompts a server, model files out of the file cache before
each server starts. The limit is a cgroup: the client and its server run under
`systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0`. RipperPC (503 GiB of host
memory, RTX PRO 6000). Three fresh servers a side in the order stock, runtime, runtime, stock,
stock, runtime; each cell is the lowest and highest of the three.

| Host memory | Side | First prompt | Second prompt | Steady step | Peak host memory not a mapped file |
| --- | --- | --- | --- | --- | --- |
| 30 GiB limit | stock ComfyUI | 33.3 - 33.6 s | 20.7 - 21.2 s | 2364 - 2414 ms | 13.0 GiB |
| 30 GiB limit | runtime `337be5a` | 31.9 - 32.0 s | 18.3 - 18.8 s | 2288 - 2311 ms | 26.7 GiB |
| no limit | stock ComfyUI | 33.2 - 33.5 s | 20.5 s | 2406 - 2419 ms | 13.7 GiB |
| no limit | runtime `337be5a` | 29.0 - 29.1 s | 18.3 - 18.4 s | 2311 - 2314 ms | 44.0 GiB |

Receipts: `host_ram_limit_30gib.json`, `host_ram_no_limit.json`. No allocation was refused
in any runtime run.

The runtime's first prompt, second prompt and step are each faster than stock ComfyUI's with
and without the limit. Without a limit the runtime holds 44 GiB of host memory at its peak
against stock ComfyUI's 13.7 GiB: it keeps a page-locked host copy of every weight the device
holds, made while the load reads the disk, so a model leaves the device without a copy.
`HostRamPool` gives those copies back first when host memory is asked for, and a load keeps
none when they would not fit beside every model that is loading.

## Before a load kept host copies of what the device holds

`37f562a_host_ram_limit_30gib.json` and `37f562a_host_ram_no_limit.json` are the same three
runs a side with the library built from `37f562a`. Under the limit the runtime's first prompt
took 32.6 to 32.9 s against 32.8 to 33.8 s for stock ComfyUI; without a limit 33.7 to 34.0 s
against 33.3 to 34.5 s. The text encoder took 2.3 s to leave the device the first time, 1.8 s
of it making 13 GiB of page-locked host buffers. From `186279e` a load makes those buffers on
four threads while the disk is read, and the text encoder leaves the device in 0.06 s.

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
