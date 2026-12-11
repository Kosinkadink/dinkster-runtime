# Step time in the ComfyUI server: stock against dinkster-runtime

Each row is one receipt in this directory. Step time is the median of the steps after the
first, from the server's own progress events. A side is called faster or slower only when
the medians differ by more than the larger run-to-run spread.

| Workflow | Memory left (GiB) | ComfyUI step (ms) | Runtime step (ms) | ComfyUI first prompt (s) | Runtime first prompt (s) | ComfyUI peak (GiB) | Runtime peak (GiB) | Verdict | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 15.0 | 446 | 462 | 16.1 | 18.9 | 15.0 | 13.7 | runtime slower | flux1_dev_15gib.json |
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 8.0 | 644 | 707 | 21.0 | 24.8 | 8.0 | 8.0 | runtime slower | flux1_dev_8gib.json |
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 95.0 | 244 | 226 | 9.4 | 9.9 | 35.0 | 35.8 | runtime faster | flux1_dev_whole_card.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 657 | 393 | 34.7 | 38.4 | 14.8 | 15.0 | runtime faster | ltx25_cfg1_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 454 | 237 | 29.4 | 30.0 | 30.9 | 27.7 | runtime faster | ltx25_cfg1_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 649 | 570 | 39.1 | 44.4 | 8.0 | 8.0 | equal | ltx25_cfg1_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 477 | 236 | 28.9 | 30.2 | 41.8 | 42.9 | runtime faster | ltx25_cfg1_whole_card.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 677 | 552 | 40.1 | 41.8 | 14.9 | 14.8 | runtime faster | ltx25_cfg3_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 492 | 474 | 32.4 | 35.4 | 31.0 | 27.9 | runtime faster | ltx25_cfg3_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 701 | 636 | 44.4 | 48.4 | 8.0 | 8.0 | equal | ltx25_cfg3_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 489 | 474 | 33.1 | 36.4 | 41.8 | 43.1 | runtime faster | ltx25_cfg3_whole_card.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 15.0 | 2643 | 2549 | 65.2 | 74.9 | 15.0 | 14.8 | runtime faster | minimax_h3_15gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 31.0 | 2644 | 2556 | 63.3 | 64.0 | 31.0 | 30.9 | runtime faster | minimax_h3_31gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 95.0 | 2619 | 2535 | 62.8 | 63.2 | 40.3 | 44.7 | runtime faster | minimax_h3_whole_card.json |
