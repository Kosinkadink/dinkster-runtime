# H3 per-step sampler trace

Diagnostic only. Nothing here is shipped, and the one source change it comes with
(`mod lane_trace` in `crates/dinkster-samplers/src/lib.rs`) must never be merged.

The trace copies the solver state and the model's prediction at every step of one
MiniMax H3 sampling run on each side, so that the first step at which the two samplers
part can be read from files. It changes no value, graph, input, model or setting.

- `mod lane_trace`, native side. `CFGGuider::sample_from_state` writes `x-NN`,
  `denoised-NN`, `x_end-NN` (before the latents are finished) and `x_return-NN` as raw
  little-endian `f32`, video and audio apart, and one line per write in `steps.jsonl`.
  Inert unless `<temp dir>/lane-h3-trace` exists.
- `lane_h3_step_trace.py` and `lane_h3_step_trace.pth`, stock ComfyUI side. Placed in the
  site-packages of the interpreter that runs the stock server. Inert unless
  `LANE_H3_TRACE_DIR` names a directory. Wraps `comfy.k_diffusion.sampling.res_multistep`
  and reads each step through the solver's own callback.
- `_lane_conditioning_control.py`, native side, beside the fidelity tap in the lane's
  pack wrapper. Replaces the text encoder's output with a recorded tensor and stops the
  run unless every recorded digest holds, so both samplers start from the same text rows.
- `test_step_trace.py`: runs ComfyUI's solver on a toy model with and without the stock
  trace and requires bit-identical results.

A trace counts only when the run's outputs are byte-identical to the same run without
it.
