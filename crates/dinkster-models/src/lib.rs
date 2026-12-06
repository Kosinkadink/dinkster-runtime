//! Model Implementations for `dinkster-infer-rs`:
//! - `qwen3_vl`: Qwen3-VL-32B (50-layer truncated INT8 ConvRot + Sibling QKV/GateUp Fusion + Zero-VRAM Embedding Gather)
//! - `minimax_h3`: MiniMax H3 Joint Audio+Video DiT (50-layer + ScheduleHoister + SequenceTiler + GPU LoRA Merger + BlockStreamer CudaGraphs)
//! - `minimax_video_vae`: MiniMax H3 3D ViT Video VAE Decoder (36-layer + Batched Tile Decoding + BlockStreamer CudaGraphs)
//! - `minimax_audio_vae`: MiniMax H3 32kHz Stereo Audio VAE Decoder (BigVGAN + Fused Kaiser-Sinc SnakeBeta)

pub mod minimax_audio_vae;
pub mod minimax_h3;
pub mod minimax_video_vae;
pub mod qwen3_vl;
