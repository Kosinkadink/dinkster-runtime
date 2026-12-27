//! Transformers small enough to load anywhere, with attention heads of 128, and what the
//! tests of their sequence splits share.

// Each test file uses part of this.
#![allow(dead_code)]

use anyhow::Result;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{BackendKind, BackendRegistry, ComputeBackend, CudaBackend};
use dinkster_kernels::{AttentionPrecisionPolicy, AttentionSchedule, AttentionStepContext};
use dinkster_models::unified::{DiffusionConditioning, DiffusionModel, DiffusionTensorShape};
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

/// The tensors of a checkpoint by name and shape, and whether its matrices are stored as
/// FP8 rather than F32.
#[derive(Default)]
struct Tensors(Vec<(String, Vec<usize>)>, bool);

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
    /// has the header alone and a hole where the weights would be, which reads as zeros.
    /// The hole costs no disk where the file system keeps holes; NTFS allocates it, so a
    /// test keeps such a file small. `name` keeps the files of tests that run beside each
    /// other apart.
    fn write(&self, name: &str, values: bool) -> PathBuf {
        self.write_stored(name, values, false)
    }

    /// `write` with values and every matrix of whole thirty-twos of inputs stored as
    /// MXFP8: FP8 weights of about the sizes `write` gives them, and a scale of two to the
    /// power zero for every 32 of them.
    fn write_mxfp8(&self, name: &str) -> PathBuf {
        self.write_stored(name, true, true)
    }

    fn write_stored(&self, name: &str, values: bool, mxfp8: bool) -> PathBuf {
        let mut header = String::from("{");
        let mut data = Vec::new();
        let mut data_len = 0;
        let mut state = 0x2374_u32;
        let mut entry = |header: &mut String, name: &str, dtype: &str, shape: &[usize], bytes: usize| {
            let shape = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            write!(
                header,
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{data_len},{}]}},"#,
                data_len + bytes
            )
            .unwrap();
            data_len += bytes;
        };
        for (name, shape) in &self.0 {
            let count = shape.iter().product::<usize>();
            let matrix = shape.len() == 2 && name.ends_with(".weight");
            let fp8 = self.1 && matrix;
            assert!(!(fp8 && values), "FP8 matrices are written as a hole");
            if mxfp8 && matrix && shape[1] % 32 == 0 {
                // From 1/32 to 15/128 of either sign.
                data.extend((0..count).map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 8) & 0x80 | (2 + (state >> 16 & 1)) << 3 | (state >> 20) & 7) as u8
                }));
                entry(&mut header, name, "F8_E4M3", shape, count);
                // Stored in the order the native product reads them, which fills the rows
                // up to a whole number of 128 and the blocks to one of four.
                let scales = [shape[0].div_ceil(128) * 128, (shape[1] / 32).div_ceil(4) * 4];
                let bytes = scales[0] * scales[1];
                data.extend(std::iter::repeat_n(127u8, bytes));
                entry(&mut header, &name.replace(".weight", ".weight_scale"), "U8", &scales, bytes);
                continue;
            }
            let scale = name.contains("norm") && !name.ends_with(".bias") && shape.len() == 1;
            for _ in 0..if values { count } else { 0 } {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                let value = if scale { 1.0 + noise * 0.1 } else { noise * 0.2 };
                data.extend_from_slice(&value.to_le_bytes());
            }
            let (dtype, bytes) = if fp8 { ("F8_E4M3", count) } else { ("F32", count * 4) };
            entry(&mut header, name, dtype, shape, bytes);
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

/// `write_tiny_wan` with its matrices stored as MXFP8.
pub fn write_tiny_mxfp8_wan(name: &str) -> PathBuf {
    wan(DIM, LATENT_CHANNELS, 512, 3, &[]).write_mxfp8(name)
}

/// Channels an image-to-video Wan reads beside the latent's: four of a mask and the
/// image's latent.
pub const IMAGE_CHANNELS: usize = 4 + LATENT_CHANNELS;

/// `write_tiny_wan` for image-to-video as Wan 2.2 does it: the image is channels joined
/// to the latent.
pub fn write_tiny_image_wan(name: &str) -> PathBuf {
    wan(DIM, LATENT_CHANNELS + IMAGE_CHANNELS, 512, 3, &[]).write(name, true)
}

/// Writes the header of a Wan text-to-video transformer of `width`, as Wan 2.1 and 2.2
/// publish them but with one block, and a hole for its weights: 1.7 GB for the widest.
pub fn write_wan_header(name: &str, width: usize) -> PathBuf {
    wan(width, LATENT_CHANNELS, 4 * width, 1, &[]).write(name, false)
}

/// The header of a one-block Wan of `width` that reads `reads` channels, with its
/// matrices stored as FP8, and a hole for its weights: 0.4 GB for the widest. Without
/// `input_scales` each layer rounds its activations on a scale it takes from the rows of
/// a call; with them, on the scale the checkpoint stores for the layer.
pub fn write_fp8_wan_header(name: &str, width: usize, reads: usize, input_scales: bool) -> PathBuf {
    let mut tensors = wan(width, reads, 4 * width, 1, &[]);
    tensors.1 = true;
    let matrices: Vec<_> =
        tensors.0.iter().filter(|(_, shape)| shape.len() == 2).map(|(name, _)| name.clone()).collect();
    for weight in matrices.iter().filter(|_| input_scales) {
        tensors.tensor(&weight.replace(".weight", ".input_scale"), &[1]);
    }
    tensors.write(name, false)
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
    flux(heads).write(name, true)
}

/// `write_tiny_flux` with its matrices stored as MXFP8.
pub fn write_tiny_mxfp8_flux(name: &str, heads: usize) -> PathBuf {
    flux(heads).write_mxfp8(name)
}

/// The header of `write_tiny_flux` with two heads and its matrices stored as FP8 without
/// activation scales, and a hole for its weights.
pub fn write_fp8_flux_header(name: &str) -> PathBuf {
    Tensors(flux(HEADS).0, true).write(name, false)
}

fn flux(heads: usize) -> Tensors {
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
    tensors
}

/// Writes a Qwen-Image transformer of two blocks with `heads` attention heads of 128 and
/// patches of 2 by 2. Six heads make about 45 million weights.
pub fn write_tiny_qwen_image(name: &str, heads: usize) -> PathBuf {
    qwen_image(heads).write(name, true)
}

/// `write_tiny_qwen_image` with its matrices stored as MXFP8.
pub fn write_tiny_mxfp8_qwen_image(name: &str, heads: usize) -> PathBuf {
    qwen_image(heads).write_mxfp8(name)
}

/// The header of `write_tiny_qwen_image` with two heads and its matrices stored as FP8
/// without activation scales, and a hole for its weights.
pub fn write_fp8_qwen_image_header(name: &str) -> PathBuf {
    Tensors(qwen_image(HEADS).0, true).write(name, false)
}

fn qwen_image(heads: usize) -> Tensors {
    let dim = heads * 128;
    let mut tensors = Tensors::default();
    tensors.linear("img_in", dim, PATCH);
    tensors.tensor("txt_norm.weight", &[TEXT_DIM]);
    tensors.linear("txt_in", dim, TEXT_DIM);
    tensors.linear("time_text_embed.timestep_embedder.linear_1", dim, 256);
    tensors.linear("time_text_embed.timestep_embedder.linear_2", dim, dim);
    for block in 0..2 {
        let block = format!("transformer_blocks.{block}");
        for modulation in ["img_mod.1", "txt_mod.1"] {
            tensors.linear(&format!("{block}.{modulation}"), 6 * dim, dim);
        }
        for projection in ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out"] {
            tensors.linear(&format!("{block}.attn.{projection}"), dim, dim);
        }
        for norm in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
            tensors.tensor(&format!("{block}.attn.{norm}.weight"), &[128]);
        }
        for mlp in ["img_mlp", "txt_mlp"] {
            tensors.linear(&format!("{block}.{mlp}.net.0.proj"), 4 * dim, dim);
            tensors.linear(&format!("{block}.{mlp}.net.2"), dim, 4 * dim);
        }
    }
    tensors.linear("norm_out.linear", 2 * dim, dim);
    tensors.linear("proj_out", PATCH, dim);
    tensors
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
/// heads through: host memory where `config` asks for that, as ranks without a direct
/// link do.
pub fn clique(
    backends: Vec<Arc<CudaBackend>>,
    config: Usp2dConfig,
    tokens: usize,
    heads: usize,
) -> Result<Arc<MultiGpuCommClique>> {
    let bytes = config.required_large_cap_bytes(1, tokens, heads, heads, 128);
    match config.through_host {
        true => MultiGpuCommClique::through_host_memory(backends, 16384, bytes),
        false => MultiGpuCommClique::new(backends, 16384, bytes),
    }
}

/// Heads of a model whose text and image tokens `uneven_shares_match_one_rank` divides:
/// two ranks and three can each take whole heads.
pub const SPLIT_HEADS: usize = 6;

/// Checks that a model of `SPLIT_HEADS` heads predicts the same with its text and image
/// tokens divided among ranks as on one rank, for text and images that do not divide
/// among the ranks, and that an attention method scheduled for its `blocks` blocks is
/// settled before the ranks exchange. `prompt` makes the conditioning of a prompt of so
/// many tokens. `predict` returns the prediction of one rank for `None`, and of the
/// ranks of a split for its configuration.
pub fn uneven_shares_match_one_rank(
    blocks: usize,
    prompt: impl Fn(usize) -> DiffusionConditioning,
    mut predict: impl FnMut(
        Option<Usp2dConfig>,
        &[f32],
        DiffusionTensorShape,
        &DiffusionConditioning,
    ) -> Result<Vec<f32>>,
) -> Result<()> {
    // Neither the text nor the patch rows divide among the ranks, and nearly every share
    // ends inside a patch row. 38 text tokens and 13 rows of 11 patches are 181 tokens,
    // enough that the order a head is handed its keys in shows in its sums: two ranks
    // hold 91 with one row of padding after the last, three hold 61 with two and four
    // hold 46 with three. Seven text tokens and five rows of three patches are 22: two
    // ranks hold 11 without padding. Eight text tokens and three rows of five patches,
    // the last row half outside the latent, are 23.
    for (text, height, width) in [(38, 26, 22), (7, 10, 6), (8, 5, 10)] {
        let cond = prompt(text);
        let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, height, width);
        let latent = values(shape.c * shape.h * shape.w, 3);
        let whole = predict(None, &latent, shape, &cond)?;
        assert!(whole.iter().all(|value| value.is_finite()));
        let mut at = |config: Usp2dConfig| predict(Some(config), &latent, shape, &cond);
        let case = |heads: usize, ring: usize| {
            format!("{text} text tokens and a latent of {height} by {width} on {heads} by {ring} ranks")
        };

        // Ulysses gives each rank whole heads, exchanges BF16 and hands every head its
        // keys in the order one rank holds them, the padding last. Each pass here has
        // ranks that meet through memory of its own, so none may replay what an earlier
        // one recorded.
        for heads in [2, 3] {
            for pass in ["first", "second"] {
                let split = at(Usp2dConfig::new(heads, 1, false)?)?;
                assert_eq!(split, whole, "{}, {pass} pass", case(heads, 1));
            }
        }
        // Ring joins the parts of each sum in another order, and FP8 rounds what it
        // sends to three bits. One BF16 step at the largest value is 0.0044 of it: Ring
        // lands within 0.011 of one rank on an RTX 4070 Ti and FP8 within 0.036.
        for (heads, ring) in [(1, 2), (1, 3), (1, 4), (2, 2), (2, 1), (3, 1)] {
            let exact = at(Usp2dConfig::new(heads, ring, false)?)?;
            assert!(difference(&exact, &whole) < 0.02, "{}", case(heads, ring));
            let packed = at(Usp2dConfig::new(heads, ring, true)?)?;
            assert!(difference(&packed, &whole) < 0.05, "{} with FP8", case(heads, ring));
            assert_ne!(packed, exact, "FP8 transfers left the prediction as it was");
            // Ring alone passes the same keys and values through host memory when asked.
            if heads == 1 {
                let hosted = at(Usp2dConfig::new(1, ring, false)?.through_host_memory()?)?;
                assert_eq!(hosted, exact, "{} through host memory", case(heads, ring));
            }
        }
    }

    // A linear layer rounds one row another way than it rounds several. Three text
    // tokens leave the second of two ranks one, so its text is within a step of one
    // rank's and no longer the same.
    let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, 10, 6);
    let latent = values(shape.c * shape.h * shape.w, 3);
    let config = Usp2dConfig::new(2, 1, false)?;
    let cond = prompt(3);
    let whole = predict(None, &latent, shape, &cond)?;
    let one_row = predict(Some(config), &latent, shape, &cond)?;
    assert!(difference(&one_row, &whole) < 0.02, "a rank with one text token");

    // Every rank holds text and image tokens, so one text token is refused for two.
    let refused = predict(Some(config), &latent, shape, &prompt(1)).unwrap_err();
    let words = format!("{refused:#}");
    assert!(words.contains("1 and 15 tokens leave one of 2 ranks without a token of both"), "{words}");

    // The exchange runs attention kernels of its own, so a method scheduled for the
    // blocks cannot run in it. A preferred method is reported as replaced for every
    // block and the ranks run exact attention.
    let cond = prompt(7);
    let whole = predict(None, &latent, shape, &cond)?;
    let mut at = |step: Option<(&Arc<AttentionSchedule>, usize)>, config: Usp2dConfig| {
        let _installed = step.map(|(schedule, step)| {
            let mut context = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, step, 4);
            context.schedule = Some(schedule.clone());
            context.install()
        });
        predict(Some(config), &latent, shape, &cond)
    };
    let row = |step: usize, block: usize, requested: &str, actual: &str, reason: Option<&str>| {
        serde_json::json!({
            "step": step, "block": block, "site": "self", "requested": requested, "actual": actual,
            "reason": reason,
        })
    };
    let rows = |schedule: &AttentionSchedule| -> Result<Vec<serde_json::Value>> {
        Ok(serde_json::from_str(&schedule.report()?)?)
    };
    let preferred = Arc::new(AttentionSchedule::parse(r#"{"dense": "sage2++", "require": false}"#)?);
    let prediction = at(Some((&preferred, 1)), config)?;
    assert_eq!(prediction, whole, "a preferred method changed the split prediction");
    let reason = Some("Sequence exchange requires its own attention kernel");
    let replaced: Vec<_> =
        (0..blocks).map(|block| row(1, block, "sage_int8_fp8", "ulysses", reason)).collect();
    assert_eq!(rows(&preferred)?, replaced);

    // A method required for the last block alone, in the second half of the sample. The
    // second of four steps runs and is recorded. The third is refused before a rank
    // starts: no block of its pass joins the report, the earlier step stays in it, and
    // the ranks then run the next pass.
    let last = blocks - 1;
    let json = format!(
        r#"{{"dense": "auto_exact", "require": true, "intervals": [
            {{"start": 500, "end": 1000, "blocks": [{last}], "method": "sage2++"}}]}}"#
    );
    for (config, exchange) in [(config, "ulysses"), (Usp2dConfig::new(1, 2, false)?, "ring")] {
        let required = Arc::new(AttentionSchedule::parse(&json)?);
        let ran = at(Some((&required, 1)), config)?;
        assert!(difference(&ran, &whole) < 0.02, "{exchange} under a schedule");
        let recorded: Vec<_> =
            (0..blocks).map(|block| row(1, block, "auto_exact", exchange, None)).collect();
        assert_eq!(rows(&required)?, recorded);
        let words = format!("{:#}", at(Some((&required, 2)), config).unwrap_err());
        let refusal = format!("cannot run with {exchange} at step 2, block {last}");
        assert!(words.contains(&refusal), "{words}");
        assert_eq!(rows(&required)?, recorded, "a refused {exchange} pass was recorded");
        assert_eq!(at(None, config)?, ran, "{exchange} after a refused pass");
    }

    // INT8 attention is a method the exchange runs itself, and each rank reports it for
    // every block. 181 tokens are enough for it. A head split hands a head its keys as
    // one rank holds them but keeps the queries in the order of the ranks, and INT8
    // scales small groups of query rows together, so a split rounds another way than
    // one rank does and lands as near to exact attention.
    let (cond, shape) = (prompt(38), DiffusionTensorShape::bchw(1, LATENT_CHANNELS, 26, 22));
    let latent = values(shape.c * shape.h * shape.w, 3);
    let exact = predict(None, &latent, shape, &cond)?;
    let mut int8 = |config: Option<Usp2dConfig>| -> Result<_> {
        let schedule = Arc::new(AttentionSchedule::parse(r#"{"dense": "ck_int8", "require": true}"#)?);
        let mut context = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 1, 4);
        context.schedule = Some(schedule.clone());
        let _installed = context.install();
        let prediction = predict(config, &latent, shape, &cond)?;
        Ok((prediction, rows(&schedule)?))
    };
    let (one_rank, ran) = int8(None)?;
    assert!(ran.len() == blocks && ran.iter().all(|row| row["actual"] == "ck_int8"), "{ran:?}");
    let rounding = difference(&one_rank, &exact);
    assert!(rounding > 0.0, "INT8 attention left the prediction as it was");
    for (heads, ring) in [(2, 1), (3, 1), (1, 2), (1, 3), (2, 2)] {
        let exchange = if ring > 1 { "ring" } else { "ulysses" };
        let (split, ran) = int8(Some(Usp2dConfig::new(heads, ring, false)?))?;
        let expected: Vec<_> = (0..blocks)
            .map(|block| {
                serde_json::json!({
                    "step": 1, "block": block, "site": "self", "requested": "ck_int8",
                    "actual": exchange, "kernel": "ck_int8", "reason": null,
                })
            })
            .collect();
        assert_eq!(ran, expected, "{heads} by {ring} ranks");
        let apart = difference(&split, &exact);
        assert!(apart < 2.0 * rounding.max(0.01), "{heads} by {ring} ranks: {apart}, one rank {rounding}");
    }
    Ok(())
}

/// Checks what a split does for scratch on ranks that were parked, which leaves them
/// neither weights nor scratch on their devices. `split` predicts over the ranks through
/// a group made before this is called.
///
/// Weights that come back fill their device, and a device then left no memory beyond
/// what it holds still gives the split its scratch, from the weights, and the prediction
/// it gave with room to spare. A device left no memory beyond what a parked rank holds
/// has none for weights or scratch: the split is refused the memory, and the same ranks
/// run the next split once they have room again.
pub fn a_split_takes_its_scratch_from_weights<M: DiffusionModel>(
    ranks: &mut [M],
    mut split: impl FnMut(&mut [M]) -> Result<Vec<f32>>,
) -> Result<()> {
    let roomy = split(ranks)?;
    let budgets: Vec<_> = ranks.iter().map(|rank| rank.backend().vram_budget_bytes()).collect();
    let leave = |ranks: &mut [M], weights: bool| -> Result<()> {
        for rank in ranks.iter_mut() {
            let backend = rank.backend().clone();
            backend.bind_thread();
            rank.park_to_host()?;
            if weights {
                rank.resume_on_gpu(0)?;
            }
            backend.set_budget_bytes(backend.allocated_vram_bytes());
        }
        Ok(())
    };
    leave(ranks, true)?;
    assert_eq!(split(ranks)?, roomy, "a split of ranks whose weights fill their devices");

    leave(ranks, false)?;
    let refused = split(ranks).unwrap_err();
    assert!(
        refused.chain().any(|cause| cause.is::<dinkster_hal::DeviceMemoryRefused>()),
        "{refused:#}"
    );
    for (rank, budget) in ranks.iter().zip(budgets) {
        rank.backend().set_budget_bytes(budget);
    }
    assert_eq!(split(ranks)?, roomy, "a split after one that was refused memory");
    Ok(())
}
