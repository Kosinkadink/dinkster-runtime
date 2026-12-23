# H3 fidelity capture taps

Diagnostic only. Nothing here is built, imported or shipped by the runtime.

These files observe values at return boundaries of one MiniMax H3 run on each side and
write copies of them to disk. They change no value, graph, input, model or setting.

- `_lane_fidelity_tap.py`: native side. Placed beside the MiniMax pack's modules in a
  lane-built pack wrapper and installed by the three lines at the end of
  `managed_catalog.py`. Taps the tokenizer result, the text encoder's `encode_buffer`,
  the sampler's `sample_av`, and the first frames and the waveform of the two
  decoders' `decode_buffer`. Files go to the worker's temporary directory.
- `lane_h3_fidelity_tap.py` and `lane_h3_fidelity_tap.pth`: stock ComfyUI side. Placed
  in the site-packages of the interpreter that runs the stock server. Inert unless
  `LANE_H3_TAP_DIR` names a directory. Taps `CLIP.tokenize`,
  `CLIP.encode_from_tokens_scheduled`, `CFGGuider.sample` and `VAE.decode`.

A capture counts only when the run's outputs are byte-identical to the same run without
the taps.
