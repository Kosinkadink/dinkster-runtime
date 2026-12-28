//! Native model implementations and their shared diffusion interface.

pub mod audio_music;
pub mod autoencoder_kl;
pub mod controlnet;
pub mod dit_control;
pub mod flux;
pub mod host_demand;
mod host_layout;
mod lane_tap;
pub mod image_backbones_ext;
pub mod llm;
pub mod ltx2;
pub mod ltx_media;
pub mod managed;
pub mod minimax_audio_vae;
pub mod minimax_h3;
pub mod minimax_video_vae;
pub mod minimax_video_vae_encode;
pub mod nextdit;
pub mod qwen3_vl;
pub mod qwen3_vl_vision;
pub mod qwen_image;
pub mod qwen_image_text;
pub mod sd3_hidream;
pub mod structural_concat;
pub mod tae;
pub mod text_encoder_group;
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

use dinkster_nn::shared_host::DiskSourceStamp;
use std::sync::{Arc, Mutex, OnceLock, Weak};

fn distinct_gpus(backends: &[Arc<dinkster_hal::CudaBackend>]) -> bool {
    use dinkster_hal::ComputeBackend;
    !backends.is_empty() && backends.iter().enumerate().all(|(r, be)| {
        !be.computes_in_host_memory()
            && be.kind() == backends[0].kind()
            && backends[..r]
                .iter()
                .all(|other| other.device_ordinal() != be.device_ordinal())
    })
}

type HostRegistry<T> = OnceLock<Mutex<std::collections::HashMap<DiskSourceStamp, Weak<T>>>>;

// Publish only the owner under the registry lock. Each owner serializes its
// own checkpoint reads so unrelated models can load concurrently.
fn shared_host_owner<T: dinkster_hal::HostRamReclaimer + 'static>(
    registry: &HostRegistry<T>,
    path: &std::path::Path,
    create: impl FnOnce(DiskSourceStamp) -> T,
) -> anyhow::Result<Arc<T>> {
    let source = DiskSourceStamp::capture(path)?;
    Ok(shared_checkpoint_owner(registry, source, |source| {
        let owner = Arc::new(create(source));
        let holder: Arc<dyn dinkster_hal::HostRamReclaimer> = owner.clone();
        dinkster_hal::HostRamPool::global().register_holder(Arc::downgrade(&holder));
        owner
    }))
}

fn shared_checkpoint_owner<T>(
    registry: &HostRegistry<T>,
    source: DiskSourceStamp,
    create: impl FnOnce(DiskSourceStamp) -> Arc<T>,
) -> Arc<T> {
    let mut owners = registry.get_or_init(Default::default).lock().unwrap();
    owners.retain(|_, owner| owner.strong_count() > 0);
    if let Some(owner) = owners.get(&source).and_then(Weak::upgrade) {
        return owner;
    }
    let owner = create(source.clone());
    owners.insert(source, Arc::downgrade(&owner));
    owner
}

// Stems mix quantized projections with BF16 norms, convolutions and embeddings.
// Count only the selected modules, even in checkpoints containing other models.
fn stem_capacity(
    st: &dinkster_safetensors::SafetensorsFile,
    prefix: &str,
    modules: &[&str],
) -> anyhow::Result<usize> {
    let mut bytes = 0;
    for name in st.tensor_names() {
        let Some(relative) = name.strip_prefix(prefix) else {
            continue;
        };
        if !modules.iter().any(|module| relative.starts_with(module)) {
            continue;
        }
        let Some((layer, field)) = name.rsplit_once('.') else {
            continue;
        };
        let meta = st.meta(name)?;
        match field {
            "weight" if meta.shape.len() == 2 && relative != "trainable_cond_mask.weight" => {
                bytes += dinkster_nn::estimate_packed_linear_bytes(
                    st,
                    layer,
                    dinkster_hal::DType::BF16,
                )?;
            }
            // The projection estimate already includes its bias.
            "bias" if st.meta(&format!("{layer}.weight"))?.shape.len() == 2 => (),
            "weight" | "bias" | "scale" | "modulation" | "emb_pos" => {
                bytes += (meta.numel() * 2).next_multiple_of(256);
            }
            _ => (),
        }
    }
    Ok(bytes)
}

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
