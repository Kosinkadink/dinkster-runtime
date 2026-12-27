//! Transformers small enough to load anywhere, with attention heads of 128, and what the
//! tests of their sequence splits share.

// Each test file uses part of this.
#![allow(dead_code)]

use anyhow::Result;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{BackendKind, BackendRegistry, CudaBackend};
use dinkster_nn::Usp2dConfig;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

/// Width of the tiny models.
pub const DIM: usize = 256;
pub const HEADS: usize = DIM / 128;
pub const TEXT_DIM: usize = 64;
pub const POOLED_DIM: usize = 32;
pub const LATENT_CHANNELS: usize = 16;
/// Values of a patch of 2 by 2 latent values.
const PATCH: usize = 4 * LATENT_CHANNELS;

/// The tensors of a checkpoint by name and shape.
#[derive(Default)]
struct Tensors(Vec<(String, Vec<usize>)>);

impl Tensors {
    fn tensor(&mut self, name: &str, shape: &[usize]) {
        self.0.push((name.to_string(), shape.to_vec()));
    }

    fn linear(&mut self, name: &str, out: usize, input: usize) {
        self.tensor(&format!("{name}.weight"), &[out, input]);
        self.tensor(&format!("{name}.bias"), &[out]);
    }

    /// Writes the tensors to a new file in the system's temporary directory and returns
    /// its path. Values differ from weight to weight, so every token's prediction depends
    /// on every other token's, and norm scales stay near one. Without `values` the file
    /// has the header alone and a hole where the weights would be, which costs no disk
    /// and reads as zeros. `name` keeps the files of tests that run beside each other
    /// apart.
    fn write(&self, name: &str, values: bool) -> PathBuf {
        let mut header = String::from("{");
        let mut data = Vec::new();
        let mut data_len = 0;
        let mut state = 0x2374_u32;
        for (name, shape) in &self.0 {
            let start = data_len;
            let count = shape.iter().product::<usize>();
            data_len += count * 4;
            let scale = name.contains("norm") && !name.ends_with(".bias");
            for _ in 0..if values { count } else { 0 } {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                let value = if scale { 1.0 + noise * 0.1 } else { noise * 0.2 };
                data.extend_from_slice(&value.to_le_bytes());
            }
            let shape = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            write!(
                header,
                r#""{name}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{start},{data_len}]}},"#
            )
            .unwrap();
        }
        header.pop();
        header.push('}');
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        let whole = (file.len() + data_len) as u64;
        file.extend_from_slice(&data);
        let path = std::env::temp_dir()
            .join(format!("dinkster-tiny-{}-{name}.safetensors", std::process::id()));
        std::fs::write(&path, file).unwrap();
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(whole).unwrap();
        path
    }
}

/// Writes a Wan text-to-video transformer of about 2.5 million weights: patches of 1 by 2
/// by 2 and three blocks. `extra` names tensors of one value to add.
pub fn write_tiny_wan(name: &str, extra: &[&str]) -> PathBuf {
    wan(DIM, LATENT_CHANNELS, 512, 3, extra).write(name, true)
}

/// Channels an image-to-video Wan reads beside the latent's: four of a mask and the
/// image's latent.
pub const IMAGE_CHANNELS: usize = 4 + LATENT_CHANNELS;

/// `write_tiny_wan` for image-to-video as Wan 2.2 does it: the image is channels joined
/// to the latent.
pub fn write_tiny_image_wan(name: &str) -> PathBuf {
    wan(DIM, LATENT_CHANNELS + IMAGE_CHANNELS, 512, 3, &[]).write(name, true)
}

/// Writes the header of a Wan text-to-video transformer of `width` and `blocks` blocks,
/// as Wan 2.1 and 2.2 publish them, with a hole for its weights.
pub fn write_wan_header(name: &str, width: usize, blocks: usize) -> PathBuf {
    wan(width, LATENT_CHANNELS, 4 * width, blocks, &[]).write(name, false)
}

fn wan(dim: usize, reads: usize, ffn: usize, blocks: usize, extra: &[&str]) -> Tensors {
    let mut tensors = Tensors::default();
    tensors.tensor("patch_embedding.weight", &[dim, reads, 1, 2, 2]);
    tensors.tensor("patch_embedding.bias", &[dim]);
    tensors.linear("text_embedding.0", dim, TEXT_DIM);
    tensors.linear("text_embedding.2", dim, dim);
    tensors.linear("time_embedding.0", dim, 256);
    tensors.linear("time_embedding.2", dim, dim);
    tensors.linear("time_projection.1", 6 * dim, dim);
    tensors.tensor("head.modulation", &[1, 2, dim]);
    tensors.linear("head.head", PATCH, dim);
    for block in 0..blocks {
        let block = format!("blocks.{block}");
        tensors.tensor(&format!("{block}.modulation"), &[1, 6, dim]);
        for attention in ["self_attn", "cross_attn"] {
            for part in ["q", "k", "v", "o"] {
                tensors.linear(&format!("{block}.{attention}.{part}"), dim, dim);
            }
            tensors.tensor(&format!("{block}.{attention}.norm_q.weight"), &[dim]);
            tensors.tensor(&format!("{block}.{attention}.norm_k.weight"), &[dim]);
        }
        tensors.tensor(&format!("{block}.norm3.weight"), &[dim]);
        tensors.tensor(&format!("{block}.norm3.bias"), &[dim]);
        tensors.linear(&format!("{block}.ffn.0"), ffn, dim);
        tensors.linear(&format!("{block}.ffn.2"), dim, ffn);
    }
    for name in extra {
        tensors.tensor(name, &[1]);
    }
    tensors
}

/// Writes a Flux.1 transformer with `heads` attention heads of 128 and guidance: patches
/// of 2 by 2, two double blocks and two single blocks. Two heads make about 7 million
/// weights and six about 60 million.
pub fn write_tiny_flux(name: &str, heads: usize) -> PathBuf {
    const TIMESTEP: usize = 256;
    let dim = heads * 128;
    let mlp = 4 * dim;
    let mut tensors = Tensors::default();
    tensors.linear("img_in", dim, PATCH);
    tensors.linear("txt_in", dim, TEXT_DIM);
    for (embedder, input) in [("time_in", TIMESTEP), ("vector_in", POOLED_DIM), ("guidance_in", TIMESTEP)] {
        tensors.linear(&format!("{embedder}.in_layer"), dim, input);
        tensors.linear(&format!("{embedder}.out_layer"), dim, dim);
    }
    for block in 0..2 {
        for stream in ["img", "txt"] {
            let block = format!("double_blocks.{block}.{stream}");
            tensors.linear(&format!("{block}_mod.lin"), 6 * dim, dim);
            tensors.linear(&format!("{block}_attn.qkv"), 3 * dim, dim);
            tensors.tensor(&format!("{block}_attn.norm.query_norm.scale"), &[128]);
            tensors.tensor(&format!("{block}_attn.norm.key_norm.scale"), &[128]);
            tensors.linear(&format!("{block}_attn.proj"), dim, dim);
            tensors.linear(&format!("{block}_mlp.0"), mlp, dim);
            tensors.linear(&format!("{block}_mlp.2"), dim, mlp);
        }
    }
    for block in 0..2 {
        let block = format!("single_blocks.{block}");
        tensors.linear(&format!("{block}.modulation.lin"), 3 * dim, dim);
        tensors.linear(&format!("{block}.linear1"), 3 * dim + mlp, dim);
        tensors.linear(&format!("{block}.linear2"), dim, dim + mlp);
        tensors.tensor(&format!("{block}.norm.query_norm.scale"), &[128]);
        tensors.tensor(&format!("{block}.norm.key_norm.scale"), &[128]);
    }
    tensors.linear("final_layer.adaLN_modulation.1", 2 * dim, dim);
    tensors.linear("final_layer.linear", PATCH, dim);
    tensors.write(name, true)
}

/// Values that differ from one element to the next in every direction.
pub fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count).map(|at| (((at + seed) * 2_654_435_761) % 1999) as f32 / 999.5 - 1.0).collect()
}

/// The largest difference between two predictions, as a part of the largest value.
pub fn difference(split: &[f32], whole: &[f32]) -> f32 {
    assert_eq!(split.len(), whole.len());
    let largest = whole.iter().fold(0f32, |most, value| most.max(value.abs()));
    assert!(largest > 0.01, "the prediction is nearly zero");
    let apart = split.iter().zip(whole).fold(0f32, |most, (a, b)| most.max((a - b).abs()));
    apart / largest
}

/// Whether this process can run ranks that share its first CUDA device. A process may do
/// that only when it starts CUDA with `CUDA_MODULE_LOADING=EAGER`, which this sets, so a
/// test calls it before anything opens the device and is the only test in its file.
pub fn ranks_can_share_a_device() -> Result<bool> {
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    Ok(BackendRegistry::resolve_default_kind()? == BackendKind::Cuda
        && CudaBackend::device_count() > 0)
}

/// A device of 1 GiB on the first CUDA device, for one rank.
pub fn rank_device() -> Result<Arc<CudaBackend>> {
    let backend = CudaBackend::new_on_device(0, 1 << 30)?;
    backend.bind_thread();
    Ok(backend)
}

/// What the ranks on `backends` exchange the attention of `tokens` tokens and `heads`
/// heads through.
pub fn clique(
    backends: Vec<Arc<CudaBackend>>,
    config: Usp2dConfig,
    tokens: usize,
    heads: usize,
) -> Result<Arc<MultiGpuCommClique>> {
    let bytes = config.required_large_cap_bytes(1, tokens, heads, heads, 128);
    MultiGpuCommClique::new(backends, 16384, bytes)
}
