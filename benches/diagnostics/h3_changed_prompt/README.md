# Where the changed-prompt MiniMax-H3 job leaves stock ComfyUI

Diagnostic only. Nothing here is built, imported or shipped by the runtime, and this
branch must never be merged: it carries the 41 observing lines of `../h3_step_trace` in
`crates/dinkster-samplers/src/lib.rs`.

The roomy comparison (`benches/roomy_h3_comparison` at dinkster-runtime
`d955c16889be3f6d265c94b087746d3a8050438d`, comfy-vibe-station#2374) runs each server
with a cold job (seed 1064) and then a job whose prompt and seed changed (seed 1065).
The second job's video differs from stock ComfyUI's more than the first job's does.
These files answer three questions about that second job on RipperPC GPU 1, with the
same pins and the same isolated installation as the comparison:

1. Does the job give the same output as the first job of a fresh server? Yes, on both
   systems, byte for byte. Nothing carried over from the first job.
2. Is the difference from stock particular to this machine's placement? No. The retained
   X570 series (24 GiB card, other placement, runtime fd7ee93) differs from stock in the
   same way.
3. At which stage does Dinkster first leave stock? At the diffusion model's prediction
   in step 0, from bit-identical noise and sigma and, in the control, the same text rows.

## Revisions

| part | revision |
| --- | --- |
| stock ComfyUI | 3c786618c44d24ee483cc5a5ca9f943e10a8ee3a |
| dinkster-runtime, unobserved runs | 0abbbd4d6aab3619ee4afdbb0e1d1d674733ef30 |
| dinkster-runtime, observed runs | this branch: 0abbbd4d plus the 41 lines of `mod lane_trace` |
| dinkster-nodes | a4d4664d9d30a701eeb087e75fa65d6a68158cc2 |
| Dinkster engine | a1ff09e066f74b73a5275f55ef92676b1a81aa5a |
| workflow benchmark | d2f644c108bbd7c05e9ab4c623edaea0392416e8 |

## Files

The scripts ran from `$R/fidelity` (`$F`), where `$R` is the comparison's root and
`$R/tools/environment.sh` names every path; this checkout was `$F/runtime-trace`. Their
paths name that lane. `capture.sh` is as it ran except that `make_injection.py` is now
read from this folder.

- `make_changed_first.py INPUTS OUT` writes `inputs/`: the comparison's workflow with the
  changed prompt as its literal and the second native request alone. A fresh server then
  submits exactly the graph the series submitted second (source graph sha256
  `da22cbfb...` in both).
- `run_changed_first.sh dinkster|comfyui NAME` runs that one job on a fresh server through
  the workflow benchmark, refusing any claim but GPU 1 alone.
- `run_fresh.sh` runs it once on each system with nothing added (`results/fresh.log`).
- `develop_trace.sh` builds the next generation of the isolated installation. It differs
  from the comparison's in two sources: the runtime wheel built from this branch, and
  the MiniMax pack source, which is `$R/managed/minimax` copied with
  `_lane_fidelity_tap.py` and `_lane_conditioning_control.py` added beside
  `managed_catalog.py` and the seven lines of `managed_catalog.diff` appended to it.
- `_lane_fidelity_tap.py` and `_lane_conditioning_control.py` are the modules of
  `../h3_fidelity_tap` and `../h3_conditioning_control` adapted to nodes a4d4664d, where
  `_engine` returns the engine with its grant. The control here carries no digests: it
  does nothing unless `lane-h3-inject` exists in the worker's temporary directory, and
  then reads the two digests and the shape it accepts from `expected.json` there.
- `make_injection.py` is `../h3_conditioning_control/make_injection.py` for any row
  count; it also writes that `expected.json`.
- `capture.sh` runs the three observed jobs (`results/capture.log`): stock with the tap
  and the step trace of `../h3_fidelity_tap` and `../h3_step_trace` (their `.py` and
  `.pth` files placed in the stock interpreter's site-packages and removed afterwards),
  Dinkster on the lane build, and Dinkster with stock's recorded conditioning, rounded to
  BF16, in place of the text encoder's output. The first two must reproduce the MP4 of
  the unobserved runs, and the capture stops otherwise. The engine's workers write to
  `TMPDIR`, so the Dinkster sides run with `TMPDIR=/tmp/dk-h3f-2374`.
- `analyze.py RUNS OUT_JSON` reads the taps and traces on the CPU
  (`results/analysis.json`).
- `compare_many.py SHEET.png LABEL=FILE.mp4 ...` compares saved videos pairwise and
  lists each video's cuts (`results/machines-job0.json`, `results/machines-job1.json`,
  `results/control-videos.json`).

## Results

Every guard in `results/analysis.json` passes: observed runs byte-identical to unobserved
ones, no tap error file, trace digests verified, both control notes passed.

Fresh against warm, MP4 sha256:

| system | fresh first job | second job of the series |
| --- | --- | --- |
| Dinkster | `936340fe9c213eb743843c43c0fb88dbb29e373ef7a751012dda7d2ebf6f8cf2` | the same |
| stock ComfyUI | `e134aef43c8d80d7fd28e6d414b557fd89db1383e5953e3d39595095c561e48a` | the same |

Across machines, second job, median frame PSNR and waveform correlation
(`results/machines-job1.json`; X570 videos from its retained series `cmp5`, run `s1`):

| pair | PSNR | correlation |
| --- | --- | --- |
| Dinkster RipperPC, Dinkster X570 | 18.9 dB | 0.93 |
| stock RipperPC, stock X570 | 15.2 dB | 0.71 |
| stock, Dinkster on RipperPC | 12.1 dB | 0.53 |
| stock, Dinkster on X570 | 12.6 dB | 0.69 |

All four videos have the same three shots. The cut from the black title card to the
statue is at frame 26 in both Dinkster videos, at frame 39 in stock on RipperPC and at
frame 38 in stock on X570.

Stages, seed 1065, relative RMS against stock:

| stage | result |
| --- | --- |
| token ids | equal, 265 |
| conditioning `[265, 5120]` | 2.69 percent, cosine 0.999937, worst row 218 at 18.7 percent |
| sigmas | bit-identical, 21 |
| initial noise | bit-identical, video and audio |
| solver update | each side follows its own predictions to 7.6e-8 |
| step 0 prediction, own text | 19.2 percent video, 31.1 percent audio |
| step 0 prediction, stock's text rows | 17.5 percent video, 17.5 percent audio |

With stock's text rows the step 0 video prediction differs by 6 to 8 percent in latent
frames 0 to 5 and by 23 to 54 percent in latent frames 7 to 10, the frames of the cut.
The controlled video (`a838747bfde7bcd7458620ebe39c903e122ea94b06d733f461fa4769203f6db2`)
still cuts at frame 26: 12.1 dB against stock, 20.9 dB against Dinkster with its own
text. The text difference alone moves Dinkster's step 0 prediction by 4.7 percent in
video and 33 percent in audio.

From step 1 the two models' predictions are 90 to 106 percent apart in video while the
states differ by 0.15 percent. Stock's own prediction changes by 76 percent between step 0
and step 1, most in latent frames 6 to 11, so this sample is unstable where the cut
falls.

The analysis stopped at the first material mismatch. The decoders were not compared
from a common latent, and what inside the diffusion model causes the step 0 difference
was not measured.
