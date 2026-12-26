### flux1 latent 128x128, 4 steps

| case | limits GiB | median sample s | of its reference | first sample s | hand-over | output against | devices (GiB) |
|---|---|---|---|---|---|---|---|
| probe | none | 0.875 | - | 0.92 | - | - (-) | all blocks: weights 22.39, peak 23.58 |
| reference | none | 0.877 | - | 0.92 | - | - (-) | all blocks: weights 22.39, peak 23.58 |
| aggregate | 26 | 0.880 | 1.00x | 0.93 | - | identical (reference) | all blocks: weights 22.39, peak 23.58 |
| streaming | 13 | 1.683 | 1.92x | 1.97 | - | identical (reference) | all blocks: weights 11.36, ring 0.44, peak 13.00 |
| pipeline | 13 + 13 | 0.893 | 1.02x | 0.96 | 1.4 ms x 4 | identical (reference) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| pipeline_host | 13 + 13 | 0.904 | 1.03x | 0.99 | 4.5 ms x 4 | identical (reference) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| pipeline_small_first | 10 + 16 | 0.897 | 1.02x | 0.96 | 1.5 ms x 4 | identical (reference) | blocks 0..13: weights 8.40, peak 9.99; blocks 13..57: weights 14.11, peak 15.99 |
| pipeline_small_last | 16 + 10 | 0.888 | 1.01x | 0.95 | 1.5 ms x 4 | identical (reference) | blocks 0..26: weights 14.09, peak 15.99; blocks 26..57: weights 8.42, peak 9.99 |
| moving, cut at 16 (set in 0.43 s) | 13 + 15 | 0.895 | 1.02x | 0.96 | 1.5 ms x 4 | identical (reference) | blocks 0..16: weights 10.31, peak 13.00; blocks 16..57: weights 12.20, peak 15.00 |
| moving, cut at 14 (set in 0.06 s) | 13 + 15 | 0.899 | 1.02x | 0.90 | 1.4 ms x 4 | identical (reference) | blocks 0..14: weights 9.04, peak 13.00; blocks 14..57: weights 13.47, peak 15.00 |
| moving, cut at 16 (set in 0.06 s) | 13 + 15 | 0.899 | 1.02x | 0.90 | 1.5 ms x 4 | identical (reference) | blocks 0..16: weights 10.31, peak 13.00; blocks 16..57: weights 12.20, peak 15.00 |
| moving_host, cut at 16 (set in 0.42 s) | 13 + 15 | 0.909 | 1.04x | 0.99 | 4.4 ms x 4 | identical (reference) | blocks 0..16: weights 10.31, peak 12.99; blocks 16..57: weights 12.20, peak 14.99 |
| moving_host, cut at 14 (set in 0.06 s) | 13 + 15 | 0.914 | 1.04x | 0.91 | 4.5 ms x 4 | identical (reference) | blocks 0..14: weights 9.04, peak 12.99; blocks 14..57: weights 13.47, peak 14.99 |
| moving_host, cut at 16 (set in 0.06 s) | 13 + 15 | 0.913 | 1.04x | 0.91 | 4.4 ms x 4 | identical (reference) | blocks 0..16: weights 10.31, peak 12.99; blocks 16..57: weights 12.20, peak 14.99 |
| refusal, after lifting the windows | 13 + 13 | 1.685 | 1.92x | 2.40 | - | identical (reference) | all blocks: weights 11.36, ring 0.44, peak 13.00; all blocks: weights 12.02, ring 0.38, peak 13.00 |
| reference_hooks | none | 0.904 | - | 0.97 | - | - (-) | all blocks: weights 22.55, peak 23.79 |
| streaming_hooks | 13.5 | 1.631 | 1.80x | 1.86 | - | identical (reference_hooks) | all blocks: weights 11.87, ring 0.38, peak 13.50 |
| pipeline_hooks | 13.5 + 13.5 | 0.910 | 1.01x | 1.00 | 1.4 ms x 4 | identical (reference_hooks) | blocks 0..17: weights 11.11, peak 13.49; blocks 17..57: weights 11.73, peak 13.49 |
| pipeline_hooks_host | 13.5 + 13.5 | 0.922 | 1.02x | 1.03 | 4.5 ms x 4 | identical (reference_hooks) | blocks 0..17: weights 11.11, peak 13.49; blocks 17..57: weights 11.73, peak 13.49 |
| reference_cfg | none | 1.797 | - | 1.83 | - | - (-) | all blocks: weights 22.39, peak 23.58 |
| streaming_cfg | 13 | 3.369 | 1.87x | 3.65 | - | identical (reference_cfg) | all blocks: weights 11.36, ring 0.44, peak 13.00 |
| pipeline_cfg | 13 + 13 | 1.796 | 1.00x | 1.86 | 1.6 ms x 8 | identical (reference_cfg) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| pipeline_cfg_host | 13 + 13 | 1.819 | 1.01x | 1.90 | 4.3 ms x 8 | identical (reference_cfg) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| overlapped_cfg | 13 + 13 | 1.533 | 0.85x | 1.60 | 1.5 ms x 8 | identical (reference_cfg) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| overlapped_cfg_host | 13 + 13 | 1.567 | 0.87x | 1.65 | 6.0 ms x 8 | identical (reference_cfg) | blocks 0..17: weights 10.95, peak 12.99; blocks 17..57: weights 11.56, peak 12.99 |
| guidance_cfg | 13 + 13 | 1.688 | 0.94x | 2.12 | - | identical (reference_cfg) | all blocks: weights 11.36, ring 0.44, peak 13.00; all blocks: weights 11.36, ring 0.44, peak 13.00 |
| guidance_cfg_roomy | none | 0.937 | 0.52x | 0.98 | - | identical (reference_cfg) | all blocks: weights 22.39, peak 23.58; all blocks: weights 22.39, peak 23.58 |

- `probe`: 57 blocks, 22.266 GiB whole, largest 0.637 GiB; 1.314 GiB beside the blocks at the device's peak.
- `moving`: moved cut against first identical; moved back against first identical; a cut that still fits is kept: True.
- `moving_host`: moved cut against first identical; moved back against first identical; a cut that still fits is kept: True.
- `refusal`: windows [0, 56, 57] gave `blocks 0..56 need 22526 MiB on the device whole and 11962 MiB is available` (typed BlockWindowDoesNotFit: True); the rooms [11.5, 11.5] GiB would have cut at [0, 17, 57].
- `controls`: window on a model with a control: `a block window does not carry control residuals between devices; detach the controls or run the model on one device`; forward over a window with a control: `a block window does not carry control residuals between devices; detach the controls or run the model on one device`.
- All 12 two-device rows that report it read one host copy of the weights.

### minimax_h3 latent 17x45x80, audio 93, 4 steps

| case | limits GiB | median sample s | of its reference | first sample s | hand-over | output against | devices (GiB) |
|---|---|---|---|---|---|---|---|
| probe | none | 7.763 | - | 7.66 | - | - (-) | all blocks: weights 17.98, peak 30.96 |
| reference | none | 7.879 | - | 7.80 | - | - (-) | all blocks: weights 17.98, peak 30.96 |
| aggregate | 26 | 7.917 | 1.00x | 8.07 | - | identical (reference) | all blocks: weights 17.98, peak 25.99 |
| streaming | 13 | 8.001 | 1.02x | 8.38 | - | identical (reference) | all blocks: weights 9.63, ring 0.38, peak 13.00 |
| pipeline | 13 + 13 | 7.918 | 1.00x | 8.35 | 6.8 ms x 4 | identical (reference) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| pipeline_host | 13 + 13 | 8.320 | 1.06x | 8.72 | 104.0 ms x 4 | identical (reference) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| pipeline_small_first | 11 + 15 | 8.000 | 1.02x | 8.32 | 6.8 ms x 4 | identical (reference) | blocks 0..19: weights 6.83, peak 10.99; blocks 19..50: weights 11.15, peak 14.98 |
| pipeline_small_last | 15 + 11 | 7.944 | 1.01x | 7.97 | 6.8 ms x 4 | identical (reference) | blocks 0..30: weights 10.79, peak 14.98; blocks 30..50: weights 7.19, peak 10.99 |
| moving, cut at 22 (set in 0.12 s) | 13 + 15 | 8.011 | 1.02x | 8.38 | 6.8 ms x 4 | identical (reference) | blocks 0..22: weights 7.91, peak 12.98; blocks 22..50: weights 10.07, peak 14.99 |
| moving, cut at 18 (set in 0.07 s) | 13 + 15 | 8.106 | 1.03x | 8.08 | 6.9 ms x 4 | identical (reference) | blocks 0..18: weights 6.47, peak 12.98; blocks 18..50: weights 11.51, peak 14.99 |
| moving, cut at 22 (set in 0.07 s) | 13 + 15 | 8.115 | 1.03x | 8.11 | 6.9 ms x 4 | identical (reference) | blocks 0..22: weights 7.91, peak 12.98; blocks 22..50: weights 10.07, peak 14.99 |
| moving_host, cut at 22 (set in 0.12 s) | 13 + 15 | 8.454 | 1.07x | 8.80 | 104.0 ms x 4 | identical (reference) | blocks 0..22: weights 7.91, peak 12.98; blocks 22..50: weights 10.07, peak 14.98 |
| moving_host, cut at 18 (set in 0.07 s) | 13 + 15 | 8.530 | 1.08x | 8.52 | 105.1 ms x 4 | identical (reference) | blocks 0..18: weights 6.47, peak 12.98; blocks 18..50: weights 11.51, peak 14.98 |
| moving_host, cut at 22 (set in 0.07 s) | 13 + 15 | 8.525 | 1.08x | 8.51 | 105.8 ms x 4 | identical (reference) | blocks 0..22: weights 7.91, peak 12.98; blocks 22..50: weights 10.07, peak 14.98 |
| refusal, after lifting the windows | 13 + 13 | 8.035 | 1.02x | 8.52 | - | identical (reference) | all blocks: weights 9.63, ring 0.38, peak 13.00; all blocks: weights 12.06, ring 0.25, peak 12.99 |
| reference_hooks | none | 8.727 | - | 8.68 | - | - (-) | all blocks: weights 19.73, peak 30.96 |
| streaming_hooks | 15 | 9.421 | 1.08x | 9.84 | - | identical (reference_hooks) | all blocks: weights 11.63, ring 0.38, peak 14.98 |
| pipeline_hooks | 15 + 15 | 8.722 | 1.00x | 8.92 | 6.8 ms x 4 | identical (reference_hooks) | blocks 0..25: weights 10.74, peak 14.98; blocks 25..50: weights 10.74, peak 14.98 |
| pipeline_hooks_host | 15 + 15 | 9.124 | 1.05x | 9.31 | 104.5 ms x 4 | identical (reference_hooks) | blocks 0..25: weights 10.74, peak 14.98; blocks 25..50: weights 10.74, peak 14.98 |
| reference_cfg | none | 16.027 | - | 15.66 | - | - (-) | all blocks: weights 17.98, peak 30.96 |
| streaming_cfg | 13 | 16.090 | 1.00x | 16.39 | - | identical (reference_cfg) | all blocks: weights 9.63, ring 0.38, peak 13.00 |
| pipeline_cfg | 13 + 13 | 15.904 | 0.99x | 16.28 | 6.8 ms x 8 | identical (reference_cfg) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| pipeline_cfg_host | 13 + 13 | 16.792 | 1.05x | 17.14 | 104.1 ms x 8 | identical (reference_cfg) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| overlapped_cfg | 13 + 13 | 12.264 | 0.77x | 12.60 | 6.9 ms x 8 | identical (reference_cfg) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| overlapped_cfg_host | 13 + 13 | 13.091 | 0.82x | 13.42 | 108.5 ms x 8 | identical (reference_cfg) | blocks 0..25: weights 8.99, peak 12.98; blocks 25..50: weights 8.99, peak 12.98 |
| guidance_cfg | 13 + 13 | 8.372 | 0.52x | 8.76 | - | identical (reference_cfg) | all blocks: weights 9.69, ring 0.31, peak 13.00; all blocks: weights 9.63, ring 0.38, peak 13.00 |
| guidance_cfg_roomy | none | 8.356 | 0.52x | 8.25 | - | identical (reference_cfg) | all blocks: weights 17.98, peak 30.96; all blocks: weights 17.98, peak 20.93 |
| ring | 13 + 13 | 5.225 | 0.66x | 6.07 | - | max abs 0.982, cosine 0.9988689 (reference) | all blocks: weights 8.16, ring 0.44, peak 12.99; all blocks: weights 9.47, ring 0.38, peak 12.99 |
| ring_roomy | none | 5.117 | 0.65x | 5.15 | - | max abs 0.982, cosine 0.9988689 (reference) | all blocks: weights 17.98, peak 30.96; all blocks: weights 17.98, peak 21.12 |
| ring_fp8 | 13 + 13 | 4.598 | 0.58x | 5.34 | - | max abs 1.65, cosine 0.9962931 (reference) | all blocks: weights 8.13, ring 0.44, peak 12.99; all blocks: weights 9.44, ring 0.38, peak 12.99 |
| ring_fp8_roomy | none | 4.528 | 0.57x | 4.54 | - | max abs 1.65, cosine 0.9962931 (reference) | all blocks: weights 17.98, peak 30.96; all blocks: weights 17.98, peak 21.14 |

- `probe`: 50 blocks, 17.969 GiB whole, largest 0.359 GiB; 12.988 GiB beside the blocks at the device's peak.
- `moving`: moved cut against first identical; moved back against first identical; a cut that still fits is kept: True.
- `moving_host`: moved cut against first identical; moved back against first identical; a cut that still fits is kept: True.
- `refusal`: windows [0, 49, 50] gave `blocks 0..49 need 18032 MiB on the device whole and 10272 MiB is available` (typed BlockWindowDoesNotFit: True); the rooms [9.5, 9.5] GiB would have cut at [0, 25, 50].
- `controls`: window on a model with a control: `a block window does not carry control residuals between devices; detach the controls or run the model on one device`; forward over a window with a control: `a block window does not carry control residuals between devices`.
- All 16 two-device rows that report it read one host copy of the weights.
