//! Model Implementations for `dinkster-runtime`:
//! - `llm`: SOTA Autoregressive LLM Decode Engine (`Qwen3` / `Qwen3-VL` / `Llama` in `BF16` & `INT8 ConvRot` + Whole-Model `CUgraph`)
//! - `qwen3_vl`: Qwen3-VL-32B (50-layer truncated INT8 ConvRot + Sibling QKV/GateUp Fusion + Zero-VRAM Embedding Gather)
//! - `minimax_h3`: MiniMax H3 Joint Audio+Video DiT (`T2VA`, `I2VA`/`FL2VA`, `AddGuide`, `Ref2VA`, Window-Fused `ContextWindows`)
//! - `ltx2`: LTX-2.5 22B Joint Audio+Video DiT (48-layer Dual-Stream AV DiT + 8-layer Connectors on shared `BlockStreamer`)
//! - `minimax_video_vae`: MiniMax H3 3D ViT Video VAE Decoder (36-layer + Batched Tile Decoding + BlockStreamer CudaGraphs)
//! - `minimax_audio_vae`: MiniMax H3 32kHz Stereo Audio VAE Decoder (BigVGAN + Fused Kaiser-Sinc SnakeBeta)

pub mod audio_music;
pub mod autoencoder_kl;
pub mod controlnet;
pub mod dit_control;
pub mod flux;
pub mod image_backbones_ext;
pub mod llm;
pub mod ltx2;
pub mod ltx_media;
pub mod minimax_audio_vae;
pub mod minimax_h3;
pub mod minimax_video_vae;
pub mod minimax_video_vae_encode;
pub mod nextdit;
pub mod qwen3_vl;
pub mod qwen3_vl_vision;
pub mod qwen_image;
pub mod sd3_hidream;
pub mod structural_concat;
pub mod tae;
pub mod text_encoders;
pub mod three_d;
pub mod tiled_nd;
pub mod unet;
pub mod unet_control_ext;
pub mod unified;
pub mod upscale;
pub mod video_backbones_ext;
pub mod video_vae_ext;
pub mod vision_encoders;
pub mod vision_preprocessors;
pub mod wan;
pub mod wan_ext;
pub mod wan_vae;
