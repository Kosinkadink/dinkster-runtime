# Step time in the ComfyUI server: stock against dinkster-runtime

Each row is one receipt in this directory. Step time is the median of the steps after the
first, from the server's own progress events. A side is called faster or slower only when
the medians differ by more than the larger run-to-run spread.

| Workflow | Memory left (GiB) | ComfyUI step (ms) | Runtime step (ms) | ComfyUI first prompt (s) | Runtime first prompt (s) | ComfyUI peak (GiB) | Runtime peak (GiB) | Verdict | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 15.0 | 2643 | 2549 | 65.2 | 74.9 | 15.0 | 14.8 | runtime faster | minimax_h3_15gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 31.0 | 2644 | 2556 | 63.3 | 64.0 | 31.0 | 30.9 | runtime faster | minimax_h3_31gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 95.0 | 2626 | 2542 | 62.6 | 63.3 | 40.3 | 31.2 | runtime faster | minimax_h3_whole_card.json |
