# Where the changed-prompt MiniMax-H3 job leaves stock ComfyUI

Diagnostic only. Nothing here is built, imported or shipped by the runtime, and this
branch must never be merged: it carries the 41 observing lines of `../h3_step_trace` in
`crates/dinkster-samplers/src/lib.rs` and a rounding switch in
`crates/dinkster-safetensors/src/lib.rs` (`read_f32_vec`).

The roomy comparison (`benches/roomy_h3_comparison` at dinkster-runtime
`d955c16889be3f6d265c94b087746d3a8050438d`, comfy-vibe-station#2374) runs each server
with a cold job (seed 1064) and then a job whose prompt and seed changed (seed 1065).
The second job's video differs from stock ComfyUI's more than the first job's does.
These files answer three questions about that second job on RipperPC GPU 1, with the
same pins and the same isolated installation as the comparison:

1. Does the job give the same output as the first job of a fresh server? Yes, on both
   systems, byte for byte. Nothing carried over from the first job.
2. Is the difference from stock particular to this machine's placement? Not isolated.
   The retained X570 series shows similar cuts on a different revision; it also differs
   from this run in GPU, placement, engine revision and stock's Torch. It is not a
   same-build placement control, and no run here used another placement.
3. At which stage does Dinkster first leave stock? At the diffusion model's prediction
   in step 0, from bit-identical noise and sigma and, in the control, stock's recorded
   text rows rounded to BF16. Measured on RipperPC only.
4. Does the precision at which stock holds the checkpoint's float32 layers account for
   it? For most of the video difference and for the cut, yes: with those layers rounded
   to BF16 the step 0 video prediction is 4.0 percent from stock's instead of 17.5, and
   the cut moves from frame 26 to frame 38 (stock: 39). The audio prediction stays 12.6
   percent away. See "The rounded-weight runs".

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
(`results/machines-job1.json`; X570 videos from its retained series `cmp5`, run `s1`).
This comparison is indirect: X570 ran an RTX 4090 that cannot hold the model whole,
runtime fd7ee93 (307 commits before 0abbbd4d), engine 26305428 and stock on Torch
2.14.1, against an RTX PRO 6000 with the model resident, engine a1ff09e0 and stock on
Torch 2.15.0 here. Stock ComfyUI and the diffusion checkpoint are the same on both.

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
| step 0 prediction, stock's recorded text rows rounded to BF16 | 17.5 percent video, 17.5 percent audio |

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

## The rounded-weight runs

`capture_round.sh` (`results/capture-round.log`, one claim of GPU 1, 04:59:51 to 05:08:00
UTC on 2026-12-26) runs the control three more times on a lane build that adds a switch
to `read_f32_vec`: when `lane-h3-bf16-island` exists in the worker's temporary directory,
the checkpoint's float32 `time_embedder`, `video_patch_proj`, `audio_patch_proj` and
`final_layer` output heads are returned rounded to BF16 and each rounded tensor is noted
there; with a file `weights-only` in that folder the biases stay as stored. The build is
`develop_trace.sh` with `WHEELS` naming the new wheel. Every run gets stock's recorded
conditioning rounded to BF16, noise and sigmas are bit-identical to stock's, and nothing
else differs between the runs.

1. Switch not armed: MP4 `a838747b...6db2` and all 84 traced states and predictions equal
   the control of `capture.sh` bit for bit, so the build changes nothing by itself.
2. Weights and biases rounded (the rounding of the seed 1064 diagnosis): MP4
   `0e8989cdd3dddb71298c5f4f9a8ed3958892fe208e10ed2ba5945a415e419f8e`; all twelve tensors
   noted, in one process (40 reads; the kept note file lists each tensor once).
3. Weights only: MP4 `2a4ab308f66636d92c16fee6973b1a8dbe54df2e35c2aeb9c6c4513e177af4fe`;
   the six weights noted. By source, stock casts these weights to BF16 on load and,
   loading with assign under dynamic VRAM, may keep the biases as stored; runs 2 and 3
   bracket that.

`analyze_round.py RUNS OUT_JSON` (`results/analysis-round.json`, all guards pass) and
`compare_many.py` (`results/round-videos.json`):

| run | step 0 video | step 0 audio | step 0 video, latent frames 7 to 10 | end state video | cut to the statue | median PSNR to stock |
| --- | --- | --- | --- | --- | --- | --- |
| stored weights (control) | 17.5 percent | 17.5 percent | 23 to 54 percent | 91 percent | frame 26 | 12.1 dB |
| weights and biases rounded | 4.0 percent | 12.6 percent | 4 to 12 percent | 59 percent | frame 38 | 14.6 dB |
| weights only rounded | 7.0 percent | 11.7 percent | 7 to 22 percent | 67 percent | frame 38 | 13.9 dB |

Stock cuts at frame 39 here and at frame 38 in X570's series, and stock on X570 is 15.2 dB
from stock here. The rounding alone moves the step 0 prediction by 14.3 percent in video
and 12.9 percent in audio. Later steps still part (video prediction 24 percent at step 1
and 50 to 70 percent after it in run 2), as two runs of this sample do from any small
difference.

What this shows: the precision of those layers accounts for most of the step 0 video
difference of this sample and for its cut frame. What it does not show: why the audio
prediction stays 12 percent from stock's, what makes the remaining 4 percent in video,
and which of the two bias treatments stock has (run 2 is the closer one in video, run 3
in audio).

## Weight precision in the two loaders, from source

From source and retained records only; nothing was run for it. comfy-vibe-station#2374
comment 7939770027 found for seed 1064 at runtime 82adde6 that stock's loader rounds the
checkpoint's float32 time embedder, patch projections and output heads to BF16 while the
runtime uses them as stored. That difference is still present in both loaders of this
run:

- The checkpoint (sha256 `7ad4c73e...96a5`, the file X570 used) stores
  `time_embedder.proj_in`, `time_embedder.proj_out`, `video_patch_proj`,
  `audio_patch_proj`, `final_layer.video_out` and `final_layer.audio_out`, weights and
  biases, as F32 with no quantization entry.
- Stock 3c786618: `comfy/ldm/minimax/model.py` asks for float32 on these layers (lines
  346, 349, 541, 543, 549). With a quantized checkpoint `pick_operations` returns the
  mixed precision operations (`comfy/ops.py` 2011 to 2016), whose Linear takes the
  compute type whatever was asked (1577) and casts an unquantized weight to it on load
  (1400). The stock log of these runs says `Using mixed precision operations` and
  `model weight dtype torch.bfloat16, manual cast: torch.bfloat16`. This is by source
  and log; it was shown by bits on X570 only.
- Runtime 0abbbd4d: `fill_rows` in `crates/dinkster-models/src/minimax_h3.rs` reads the
  time embedder with `read_f32_vec` and evaluates both layers on the host in float32
  (lines 1941 to 1975), textually identical at 82adde6, 26d7118, 7bdc31f, fd7ee93 and
  0abbbd4d. `pack_head` packs the patch projections and output heads as `DType::F32`
  (2926 to 2935), and `effective_unquantized_dtype` in `crates/dinkster-nn/src/lib.rs`
  (1741 to 1754, identical at 82adde6 and 0abbbd4d) keeps a weight stored as F32 in F32
  in a mixed checkpoint.

The rounded-weight runs above measured what this means for seed 1065. On seed
1064, one step with only the diffusion model routed, rounding those weights moved the
runtime's first velocity from 8.8 percent video and 3.2 percent audio to 2.2 and 2.1
percent of stock's. The step 0 distance here is larger than seed 1064's in the full run
(10.1 and 17.3 percent), and the other differences that comment records were not
rechecked against these revisions.
