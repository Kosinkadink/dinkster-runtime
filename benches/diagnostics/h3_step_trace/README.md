# H3 per-step sampler trace

Diagnostic only. Nothing here is shipped, and the one source change it comes with
(`mod lane_trace` in `crates/dinkster-samplers/src/lib.rs`) must never be merged.

The trace copies the solver state and the model's prediction at every step of one
MiniMax H3 sampling run on each side, so that the first step at which the two samplers
part can be read from files. It changes no value, graph, input, model or setting.

- `mod lane_trace`, native side, added by commit
  `2ff5cb3db2c9368f7ec37ca1308557f8969274d3`: 41 lines on dinkster-runtime
  `7bdc31fc80d15b55d043a5dd4395cbde899fd86c`, the only crate change of this branch.
  `CFGGuider::sample_from_state` writes `x-NN` (state before step NN), `denoised-NN`
  (the prediction of step NN), `x_end-NN` (state after the last step, before the latents
  are finished) and `x_return-NN` (the returned latents) as raw little-endian `f32`,
  video and audio apart, and one line per write in `steps.jsonl`. Inert unless
  `<temp dir>/lane-h3-trace` exists.
- `lane_h3_step_trace.py` and `lane_h3_step_trace.pth`, stock ComfyUI side. Placed in the
  site-packages of the interpreter that runs the stock server. Inert unless
  `LANE_H3_TRACE_DIR` names a directory. Wraps `comfy.k_diffusion.sampling.res_multistep`
  and reads each step through the solver's own callback: `c0.sigmas`, `c0.x_enter`,
  `c0.x-NN`, `c0.denoised-NN`, `c0.x_return`, each with its shape and sha256 in
  `steps.jsonl`. The state is the packed latent: the video values, then the audio values.
- `test_step_trace.py COMFYUI_ROOT`: runs ComfyUI's solver on a toy model with and
  without the stock trace and requires bit-identical results. No device, no model.

The conditioning control the native side ran with, and the fidelity taps both sides ran
with, are on branch `h3-fidelity-tap-2374`
(`benches/diagnostics/h3_conditioning_control`, `benches/diagnostics/h3_fidelity_tap`).

## To repeat the traced pair

Pins: dinkster-runtime at `2ff5cb3db2c9368f7ec37ca1308557f8969274d3`, dinkster-nodes
`2ed23848762bfe1036632efa9df277b910dcc1af`, engine
`263054283c72abfca8e93b1cc308f67498e9a9e8`, stock ComfyUI
`3c786618c44d24ee483cc5a5ca9f943e10a8ee3a`. One prompt, seed 1064, `res_multistep`,
`simple`, 20 steps, one cold job on a fresh server per side.

1. Build the runtime at the commit above:
   `cargo build --release --locked -p dinkster-ffi`, then
   `python3 scripts/build_wheel.py --out-dir OUT --no-cargo-build --no-cli`.
2. Native side: install that wheel with the pack wrapper of
   `h3_conditioning_control/build_wrapper.py` and place the injected conditioning as that
   directory's README says. Create an empty `lane-h3-trace` directory in the worker's
   temporary directory and run the job once.
3. Stock side: copy the two `lane_h3_step_trace` files and the two stock files of
   `h3_fidelity_tap` into the server interpreter's site-packages, set
   `LANE_H3_TRACE_DIR` and `LANE_H3_TAP_DIR` to two empty directories and run the same
   job once.

A trace counts only when the run's MP4 and tap arrays are byte-identical to the same run
without it. With that established, compare in this order: sigmas, the state before step
0, the prediction of step 0, then each later state and prediction. Each side's recorded
states must follow from its own recorded predictions by the `res_multistep` update, which
shows the solver arithmetic apart from the model.
