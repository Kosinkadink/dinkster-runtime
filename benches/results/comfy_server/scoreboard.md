# Step time in the ComfyUI server: stock against dinkster-runtime

Each row is one receipt in this directory. Step time is the median of the steps after the
first, from the server's own progress events. A side is called faster or slower only when
the medians differ by more than the larger run-to-run spread.

| Workflow | Memory left (GiB) | ComfyUI step (ms) | Runtime step (ms) | ComfyUI first prompt (s) | Runtime first prompt (s) | ComfyUI peak (GiB) | Runtime peak (GiB) | Verdict | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 657 | 393 | 34.7 | 38.4 | 14.8 | 15.0 | runtime faster | ltx25_cfg1_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 454 | 237 | 29.4 | 30.0 | 30.9 | 27.7 | runtime faster | ltx25_cfg1_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 649 | 570 | 39.1 | 44.4 | 8.0 | 8.0 | equal | ltx25_cfg1_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 429 | 238 | 28.5 | 29.6 | 41.8 | 27.7 | runtime faster | ltx25_cfg1_whole_card.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 620 | 792 | 42.0 | 48.0 | 14.9 | 15.0 | runtime slower | ltx25_cfg3_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 493 | 480 | 33.3 | 34.6 | 30.9 | 27.7 | runtime faster | ltx25_cfg3_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 657 | 1146 | 44.5 | 51.8 | 8.0 | 8.0 | runtime slower | ltx25_cfg3_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 494 | 479 | 33.1 | 34.7 | 41.8 | 27.7 | runtime faster | ltx25_cfg3_whole_card.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 15.0 | 2643 | 2549 | 65.2 | 74.9 | 15.0 | 14.8 | runtime faster | minimax_h3_15gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 31.0 | 2644 | 2556 | 63.3 | 64.0 | 31.0 | 30.9 | runtime faster | minimax_h3_31gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 95.0 | 2626 | 2542 | 62.6 | 63.3 | 40.3 | 31.2 | runtime faster | minimax_h3_whole_card.json |
