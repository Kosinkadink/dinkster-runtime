//! Native model implementations and their shared diffusion interface.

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

// Keep an identity alive without retaining the model or relying on a reusable address.
#[derive(Debug)]
struct PrefixKv {
    owner: std::sync::Arc<()>,
    dtype: dinkster_hal::DType,
    layers: Vec<(Vec<u8>, Vec<u8>)>,
    host_bytes: usize,
}

impl Drop for PrefixKv {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(self.host_bytes);
    }
}

impl PrefixKv {
    fn capture(
        owner: &std::sync::Arc<()>,
        dtype: dinkster_hal::DType,
        tokens: usize,
        kv_dim: usize,
        layer_count: usize,
        layers: Vec<(Vec<u8>, Vec<u8>)>,
        output_bytes: usize,
    ) -> anyhow::Result<Self> {
        let bytes = tokens * kv_dim * 2;
        if layers.len() != layer_count
            || layers
                .iter()
                .any(|(k, v)| k.len() != bytes || v.len() != bytes)
        {
            anyhow::bail!(
                "prefix needs {layer_count} layers with {bytes} bytes each for keys and values"
            );
        }
        let host_bytes = output_bytes
            + layers.capacity() * std::mem::size_of::<(Vec<u8>, Vec<u8>)>()
            + layers
                .iter()
                .map(|(k, v)| k.capacity() + v.capacity())
                .sum::<usize>();
        dinkster_hal::HostRamPool::global().note_alloc(host_bytes);
        Ok(Self {
            owner: owner.clone(),
            dtype,
            layers,
            host_bytes,
        })
    }

    fn check(&self, owner: &std::sync::Arc<()>, dtype: dinkster_hal::DType) -> anyhow::Result<()> {
        if !std::sync::Arc::ptr_eq(&self.owner, owner) || self.dtype != dtype {
            anyhow::bail!("cached prefix belongs to another model instance or attention precision");
        }
        Ok(())
    }
}

// A mask edit or a single changed token can leave every sampled value unchanged.
fn conditioning_key<T: bytemuck::NoUninit>(values: &[T]) -> u64 {
    use std::hash::{DefaultHasher, Hasher};
    let mut hash = DefaultHasher::new();
    hash.write(bytemuck::cast_slice(values));
    hash.finish()
}
