## Reports

| report | all_ok | cleanup | server exit | startup s | shutdown s | peak tree RSS GiB | peak device GiB | least available RAM GiB | peak swap used | swap out bytes | page-outs | nodes executed, cached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stock-1 | True | True | -15 | 6.97 | 15.65 | 4.68 | 61.61 | 490.1 | 0 | 0 | 0.0 | 14, -; 8, - |
| dinkster-1 | True | True | 0 | 20.77 | 3.08 | 6.11 | 50.21 | 488.3 | 0 | 0 | 0.0 | 12, none; 8, clip latent preferences unet |
| stock-2 | True | True | -15 | 4.37 | 15.63 | 4.62 | 61.61 | 490.0 | 0 | 0 | 0.0 | 14, -; 8, - |
| dinkster-2 | True | True | 0 | 21.36 | 3.03 | 6.04 | 50.21 | 486.4 | 0 | 0 | 0.0 | 12, none; 8, clip latent preferences unet |
| stock-3 | True | True | -15 | 4.68 | 15.72 | 4.62 | 61.61 | 487.2 | 0 | 0 | 0.0 | 14, -; 8, - |
| dinkster-3 | True | True | 0 | 21.89 | 2.92 | 6.04 | 50.21 | 485.3 | 0 | 0 | 0.0 | 12, none; 8, clip latent preferences unet |

## cold job, seconds (pairs 1 to 3)

|  | stock | stock median | stock spread % | Dinkster | Dinkster median | Dinkster minus stock by pair | ratio of medians |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wall | 57.72, 56.75, 56.99 | 56.99 | 1.7 | 59.94, 59.58, 59.59 | 59.59 | +2.22, +2.83, +2.61 | 1.046 |
| to step 1 | 8.71, 7.68, 7.78 | 7.78 | 13.1 | 11.01, 10.83, 10.83 | 10.83 | +2.30, +3.15, +3.05 | 1.393 |
| steps 2 to last | 43.944, 44.311, 44.359 | 44.311 | 0.9 | 42.394, 42.518, 42.541 | 42.518 | -1.550, -1.793, -1.818 | 0.960 |
| after last step | 5.07, 4.76, 4.85 | 4.85 | 6.4 | 6.54, 6.23, 6.22 | 6.23 | +1.47, +1.47, +1.37 | 1.285 |
| step median | 2.358, 2.378, 2.381 | 2.378 | 1.0 | 2.231, 2.237, 2.239 | 2.237 | -0.127, -0.140, -0.142 | 0.941 |
| step least | 1.480, 1.490, 1.492 | 1.490 | 0.8 | 2.196, 2.197, 2.199 | 2.197 | +0.716, +0.707, +0.707 | 1.475 |
| step most | 2.391, 2.414, 2.417 | 2.414 | 1.1 | 2.270, 2.277, 2.280 | 2.277 | -0.121, -0.136, -0.137 | 0.943 |
| node text | 3.94, 2.88, 2.98 | 2.98 | 35.4 | 3.59, 3.41, 3.44 | 3.44 | -0.34, +0.53, +0.45 | 1.152 |
| node sampler | 49.06, 49.53, 49.53 | 49.53 | 0.9 | 49.70, 49.79, 49.77 | 49.77 | +0.64, +0.26, +0.24 | 1.005 |
| node decode | 3.05, 2.77, 2.73 | 2.77 | 11.5 | 3.90, 3.83, 3.85 | 3.85 | +0.85, +1.06, +1.12 | 1.388 |
| node video and save | 0.89, 0.86, 0.98 | 0.89 | 13.6 | 2.54, 2.27, 2.26 | 2.27 | +1.65, +1.41, +1.28 | 2.552 |
| node other nodes | 0.52, 0.46, 0.50 | 0.50 | 12.2 | 0.22, 0.14, 0.16 | 0.16 | -0.30, -0.32, -0.34 | 0.315 |
| outside nodes | 0.26, 0.25, 0.26 | 0.26 | 4.1 | -0.01, 0.14, 0.11 | 0.11 | -0.27, -0.11, -0.15 | 0.437 |

## changed prompt job, seconds (pairs 1 to 3)

|  | stock | stock median | stock spread % | Dinkster | Dinkster median | Dinkster minus stock by pair | ratio of medians |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wall | 52.85, 53.03, 53.23 | 53.03 | 0.7 | 52.04, 51.62, 51.66 | 51.66 | -0.81, -1.40, -1.57 | 0.974 |
| to step 1 | 2.32, 2.23, 2.24 | 2.24 | 4.0 | 2.98, 2.86, 2.86 | 2.86 | +0.67, +0.63, +0.62 | 1.279 |
| steps 2 to last | 46.195, 46.587, 46.641 | 46.587 | 1.0 | 43.877, 43.976, 43.985 | 43.976 | -2.318, -2.611, -2.656 | 0.944 |
| after last step | 4.34, 4.21, 4.35 | 4.34 | 3.2 | 5.18, 4.78, 4.81 | 4.81 | +0.84, +0.57, +0.46 | 1.109 |
| step median | 2.433, 2.454, 2.456 | 2.454 | 0.9 | 2.313, 2.317, 2.317 | 2.317 | -0.120, -0.137, -0.139 | 0.944 |
| step least | 2.401, 2.423, 2.425 | 2.423 | 1.0 | 2.275, 2.284, 2.284 | 2.284 | -0.126, -0.139, -0.141 | 0.943 |
| step most | 2.458, 2.474, 2.478 | 2.474 | 0.8 | 2.333, 2.342, 2.341 | 2.341 | -0.124, -0.132, -0.137 | 0.946 |
| node text | 0.69, 0.58, 0.58 | 0.58 | 19.6 | 0.07, 0.07, 0.08 | 0.07 | -0.62, -0.51, -0.50 | 0.125 |
| node sampler | 48.71, 49.13, 49.18 | 49.13 | 1.0 | 46.57, 46.67, 46.67 | 46.67 | -2.14, -2.46, -2.51 | 0.950 |
| node decode | 2.26, 2.25, 2.26 | 2.26 | 0.7 | 2.51, 2.54, 2.52 | 2.52 | +0.26, +0.29, +0.26 | 1.117 |
| node video and save | 0.93, 0.80, 0.91 | 0.91 | 13.9 | 2.42, 2.16, 2.12 | 2.16 | +1.49, +1.36, +1.21 | 2.365 |
| node other nodes | 0.00, 0.00, 0.00 | 0.00 | - | 0.04, 0.04, 0.04 | 0.04 | +0.04, +0.04, +0.04 | - |
| outside nodes | 0.26, 0.26, 0.29 | 0.26 | 12.3 | 0.42, 0.14, 0.23 | 0.23 | +0.16, -0.12, -0.06 | 0.884 |

## Seconds per node

- stock-1 cold: audio_vae=0.31, video_vae=0.13, clip=0.40, cond=3.53, unet=0.08, sigmas=0.00, sampler_select=0.00, guider=0.00, noise=0.00, sampler=49.06, decode_audio=0.60, decode_video=2.45, video=0.00, save=0.89
- stock-1 changed: cond=0.69, guider=0.00, noise=0.00, sampler=48.71, decode_audio=0.12, decode_video=2.14, video=0.00, save=0.93
- stock-2 cold: audio_vae=0.26, video_vae=0.12, clip=0.36, cond=2.53, unet=0.08, sigmas=0.00, sampler_select=0.00, guider=0.00, noise=0.00, sampler=49.53, decode_audio=0.31, decode_video=2.47, video=0.00, save=0.86
- stock-2 changed: cond=0.58, guider=0.00, noise=0.00, sampler=49.13, decode_audio=0.12, decode_video=2.13, video=0.00, save=0.80
- stock-3 cold: audio_vae=0.29, video_vae=0.12, clip=0.40, cond=2.58, unet=0.08, sigmas=0.00, sampler_select=0.00, guider=0.00, noise=0.00, sampler=49.53, decode_audio=0.31, decode_video=2.42, video=0.00, save=0.98
- stock-3 changed: cond=0.58, guider=0.00, noise=0.00, sampler=49.18, decode_audio=0.12, decode_video=2.15, video=0.00, save=0.91
- dinkster-1 cold: latent=0.14, clip=0.14, audio_vae=0.02, video_vae=0.02, unet=0.03, cond=3.45, preferences=0.01, sampler=49.70, decode_audio=0.45, decode_video=3.44, video=0.99, save=1.54
- dinkster-1 changed: audio_vae=0.02, video_vae=0.02, cond=0.07, sampler=46.57, decode_video=2.39, decode_audio=0.12, video=0.98, save=1.44
- dinkster-2 cold: latent=0.03, video_vae=0.04, audio_vae=0.02, unet=0.04, clip=0.03, preferences=0.01, cond=3.38, sampler=49.79, decode_audio=0.36, decode_video=3.47, video=0.73, save=1.54
- dinkster-2 changed: audio_vae=0.03, video_vae=0.02, cond=0.07, sampler=46.67, decode_audio=0.12, decode_video=2.42, video=0.73, save=1.43
- dinkster-3 cold: latent=0.04, audio_vae=0.05, video_vae=0.02, unet=0.03, clip=0.04, preferences=0.01, cond=3.40, sampler=49.77, decode_audio=0.37, decode_video=3.48, video=0.71, save=1.55
- dinkster-3 changed: audio_vae=0.02, video_vae=0.02, cond=0.08, sampler=46.67, decode_audio=0.12, decode_video=2.40, video=0.71, save=1.41

## Output sha256

- stock job 0: identical in all reports: f872cd9ab0e1c19eeea9dc652918a119b435b493ebe8d59f34d454bc15355c24
- stock job 1: identical in all reports: e134aef43c8d80d7fd28e6d414b557fd89db1383e5953e3d39595095c561e48a
- dinkster job 0: identical in all reports: 28dcf229e5f632c0ed67b191d043a3f074cd6219f371232709b02cd6d7175dc7
- dinkster job 1: identical in all reports: 936340fe9c213eb743843c43c0fb88dbb29e373ef7a751012dda7d2ebf6f8cf2
