# Step time in the ComfyUI server: stock against dinkster-runtime

Each row is one receipt in this directory. Step time is the median of the steps after the
first, from the server's own progress events. A side is called faster or slower only when
the medians differ by more than the larger run-to-run spread.

| Workflow | Memory left (GiB) | ComfyUI step (ms) | Runtime step (ms) | ComfyUI first prompt (s) | Runtime first prompt (s) | ComfyUI peak (GiB) | Runtime peak (GiB) | Verdict | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 15.0 | 443 | 382 | 15.4 | 15.0 | 15.0 | 14.7 | runtime faster | flux1_dev_15gib.json |
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 31.0 | 247 | 227 | 9.2 | 10.5 | 30.9 | 30.8 | runtime faster | flux1_dev_31gib.json |
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 8.0 | 644 | 649 | 22.0 | 23.0 | 8.0 | 8.0 | runtime slower | flux1_dev_8gib.json |
| Flux.1 Dev text to image, the stock template (blueprints/Text to Image (Flux.1 Dev).json): 1024x1024, 20 steps | 95.0 | 246 | 227 | 9.1 | 10.5 | 35.0 | 35.8 | runtime faster | flux1_dev_whole_card.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 614 | 275 | 34.0 | 31.9 | 15.0 | 15.0 | runtime faster | ltx25_cfg1_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 465 | 233 | 29.1 | 29.4 | 30.9 | 30.9 | runtime faster | ltx25_cfg1_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 661 | 532 | 39.0 | 40.1 | 8.0 | 8.0 | runtime faster | ltx25_cfg1_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 433 | 233 | 28.0 | 29.0 | 41.8 | 42.9 | runtime faster | ltx25_cfg1_whole_card.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 15.0 | 666 | 470 | 40.5 | 40.0 | 15.0 | 15.0 | runtime faster | ltx25_cfg3_15gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 31.0 | 493 | 472 | 33.5 | 35.6 | 31.0 | 30.8 | runtime faster | ltx25_cfg3_31gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 8.0 | 666 | 693 | 45.4 | 43.3 | 8.0 | 8.0 | equal | ltx25_cfg3_8gib.json |
| LTX-2.5 22B distilled text to video with audio, the stock template (blueprints/Text to Video (LTX-2.5).json) with prompt enhancement off: 5 s, 640x360 then upsampled to 1280x720 | 95.0 | 489 | 468 | 33.8 | 36.0 | 41.7 | 43.1 | runtime faster | ltx25_cfg3_whole_card.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 15.0 | 2614 | 2544 | 64.5 | 69.2 | 15.0 | 14.9 | runtime faster | minimax_h3_15gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 31.0 | 2631 | 2519 | 62.8 | 63.2 | 31.0 | 30.9 | runtime faster | minimax_h3_31gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 8.0 | 2621 | 2759 | 66.8 | 74.9 | 8.0 | 7.9 | runtime slower | minimax_h3_8gib.json |
| MiniMax-H3 text to video with audio, the stock template (blueprints/Image to Video (MiniMax H3).json) with no keyframes, 2 s at 1344x768, 20 steps | 95.0 | 2611 | 2501 | 63.7 | 63.0 | 40.3 | 44.7 | runtime faster | minimax_h3_whole_card.json |
