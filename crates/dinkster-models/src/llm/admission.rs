//! Checkpoint and scratch capacities shared by admission and execution.
use super::*;
use crate::text_encoder_group::{EncoderShape, EncoderTraits};
use dinkster_hal::multigpu::MAX_WORKGROUP_RANKS;
use std::collections::HashSet;

impl LlmLoadOptions {
    fn limits(&self) -> (usize, usize) {
        let seq = self.max_seq_len.max(256);
        (seq, self.max_prefill_len.max(64).min(seq))
    }

    pub(super) fn workspace(
        &self,
        cfg: &LlmArchConfig,
        tp: TpShardConfig,
        f32_acts: bool,
    ) -> LlmWorkspaceLayout {
        let (seq, rows) = self.limits();
        let partial = if tp.is_sharded() { rows } else { 1 };
        LlmWorkspaceLayout::plan(cfg, rows, seq, seq, partial, f32_acts)
    }

    pub(super) fn clique_limits(&self, cfg: &LlmArchConfig) -> (usize, usize) {
        let (_, rows) = self.limits();
        (
            cfg.hidden_size.max(8192),
            (rows * cfg.hidden_size * 2 + (4 << 20)).max(16 << 20),
        )
    }
}

impl LlmParallelMode {
    pub(super) fn parts(self, cfg: &LlmArchConfig, count: usize) -> Result<Vec<ShardPart>> {
        if !(1..=MAX_WORKGROUP_RANKS).contains(&count) {
            bail!("expected 1..={MAX_WORKGROUP_RANKS} devices");
        }
        if count == 1 {
            return Ok(vec![ShardPart::Whole]);
        }
        if self == Self::PipelineParallel && cfg.num_layers < count {
            bail!("PP={count} exceeds total layers {}", cfg.num_layers);
        }
        (0..count)
            .map(|index| {
                Ok(match self {
                    Self::TensorParallel => ShardPart::TpRank {
                        tp: TpShardConfig::new(index, count)?,
                    },
                    Self::PipelineParallel => ShardPart::Stage {
                        index,
                        of: count,
                        layers: index * cfg.num_layers / count
                            ..(index + 1) * cfg.num_layers / count,
                    },
                })
            })
            .collect()
    }
}

pub(super) struct ShardPlan {
    pub(super) layers: std::ops::Range<usize>,
    pub(super) tp: TpShardConfig,
    pub(super) want_embed: bool,
    pub(super) want_lm_head: bool,
    pub(super) role_tag: String,
    pub(super) local_cfg: LlmArchConfig,
    pub(super) block_caps: Vec<usize>,
    pub(super) layer_kv_stride_elems: usize,
}

impl ShardPart {
    pub(super) fn plan(
        self,
        st: &SafetensorsFile,
        cfg: &LlmArchConfig,
        opts: &LlmLoadOptions,
    ) -> Result<ShardPlan> {
        let unsharded = TpShardConfig::new(0, 1)?;
        let (layers, tp, role_tag) = match self {
            Self::Whole => (0..cfg.num_layers, unsharded, "qwen3_llm.layers".to_string()),
            Self::TpRank { tp } => {
                let n = tp.world_size;
                if cfg.num_q_heads % n != 0
                    || cfg.num_kv_heads % n != 0
                    || cfg.intermediate_size % n != 0
                {
                    bail!("TP={n} requires q_heads ({}), kv_heads ({}), intermediate ({}) divisible by {n}", cfg.num_q_heads, cfg.num_kv_heads, cfg.intermediate_size);
                }
                (
                    0..cfg.num_layers,
                    tp,
                    format!("qwen3_llm.tp{}of{n}.layers", tp.rank),
                )
            }
            Self::Stage { index, of, layers } => {
                if layers.is_empty() || layers.end > cfg.num_layers {
                    bail!("invalid layer range {layers:?} for pipeline stage {index} of {of}");
                }
                // Different stage boundaries must never share packed checkpoint blocks.
                let tag = format!(
                    "qwen3_llm.pp{index}of{of}.layers{}to{}",
                    layers.start, layers.end
                );
                (layers, unsharded, tag)
            }
        };
        let mut local_cfg = cfg.clone();
        local_cfg.num_q_heads /= tp.world_size;
        local_cfg.num_kv_heads /= tp.world_size;
        local_cfg.intermediate_size /= tp.world_size;
        let layer_kv_stride_elems = opts.limits().0 * local_cfg.num_kv_heads * local_cfg.head_dim;
        let mut block_caps = Vec::with_capacity(layers.len());
        for li in layers.clone() {
            let full = llm_layer_linear_bytes(st, &cfg.key_prefix, li)?;
            block_caps.push(if tp.is_sharded() {
                full / tp.world_size + (3 << 20)
            } else {
                full + (2 << 20)
            });
        }
        Ok(ShardPlan {
            want_embed: layers.start == 0,
            want_lm_head: layers.end == cfg.num_layers && tp.rank == 0,
            layers,
            tp,
            local_cfg,
            role_tag,
            block_caps,
            layer_kv_stride_elems,
        })
    }
}

impl Qwen3LlmWorkgroup {
    /// What choosing the devices of the model at `path` reads of it before it is loaded
    /// (`select_encoder`).
    pub fn traits(path: &Path) -> Result<EncoderTraits> {
        let cfg = detect_llm_arch(&SafetensorsFile::open(path)?, &LlmLoadOptions::default())?;
        let (_, whole, _) = Self::host_weight_capacity_of_ranks(path, 1)?;
        let divided = [cfg.num_q_heads, cfg.num_kv_heads, cfg.intermediate_size];
        let shape = Some(EncoderShape { layers: cfg.num_layers, divided });
        Ok(EncoderTraits { name: "A Qwen3 language model", shape, whole })
    }

    /// Host bytes of the checkpoint's packed weights with none on a device, the part of
    /// them a pass can read again, and the largest block of that part, for the model
    /// loaded as `ranks` tensor parallel ranks, which each pack their own share of every
    /// layer. One rank is the whole model, and so are the stages of a pipeline together:
    /// each keeps the layers it runs. The token embedding and the output head are
    /// counted once for every part that packs the same blocks of them.
    pub fn host_weight_capacity_of_ranks(path: &Path, ranks: usize) -> Result<(usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let opts = LlmLoadOptions::default();
        let cfg = detect_llm_arch(&st, &opts)?;
        let parts = LlmParallelMode::TensorParallel.parts(&cfg, ranks).context("Invalid tp_ranks")?;
        let mut heads = HashSet::new();
        let (mut blocks, mut largest) = (0, 0);
        for part in parts {
            let plan = part.plan(&st, &cfg, &opts)?;
            let mut caps = plan.block_caps;
            let which = LlmHeadPart::blocks(&cfg, plan.want_embed, plan.want_lm_head);
            if heads.insert(which.clone()) {
                caps.extend(head_caps(&st, &cfg, &which)?);
            }
            blocks += crate::host_layout::mapped_blocks(&caps);
            largest = caps.into_iter().fold(largest, usize::max);
        }
        let largest = crate::host_layout::mapped_blocks(&[largest]);
        Ok((blocks + dinkster_safetensors::OpenFileReadAhead::host_capacity(), blocks, largest))
    }
}

pub(super) fn kv_capacity(layers: usize, stride: usize) -> usize {
    (layers * 2 * stride * 2).max(4096)
}

#[derive(Debug, serde::Serialize)]
pub struct GenerationEstimate {
    pub host_bytes: usize,
    pub devices: Vec<RankEstimate>,
}

#[derive(Debug, serde::Serialize)]
pub struct RankEstimate {
    pub weight_bytes: usize,
    pub library_bytes: usize,
    pub workspace_bytes: usize,
    pub kv_bytes: usize,
    pub communication_bytes: usize,
}

/// Full-residency capacities, excluding driver startup and external allocations.
/// Before peer probing, allow for either mapped host rings or device rings.
pub fn estimate_generation(
    path: &Path,
    opts: &LlmLoadOptions,
    mode: LlmParallelMode,
    granularities: &[usize],
    cpu: bool,
) -> Result<GenerationEstimate> {
    if cpu && granularities.len() != 1 {
        bail!("CPU generation requires one device");
    }
    let st = SafetensorsFile::open(path)?;
    let cfg = detect_llm_arch(&st, opts)?;
    let parts = mode.parts(&cfg, granularities.len())?;
    let mut heads = HashSet::new();
    let mut host_bytes = 0;
    let mut devices = Vec::new();
    let comm = if parts.len() > 1 {
        let (elems, cap) = opts.clique_limits(&cfg);
        let (small, large) = MultiGpuCommClique::buffer_sizes(elems, cap);
        host_bytes += MultiGpuCommClique::CONTROL_BYTES + parts.len() * (small + large);
        Some([MultiGpuCommClique::SEQUENCE_BYTES, small, large])
    } else {
        None
    };
    for (part, &gran) in parts.into_iter().zip(granularities) {
        if !gran.is_power_of_two() || gran > (1 << 30) {
            bail!("invalid mapping granularity");
        }
        let align = |bytes: usize| bytes.div_ceil(gran) * gran;
        let plan = part.plan(&st, &cfg, opts)?;
        let which = LlmHeadPart::blocks(&cfg, plan.want_embed, plan.want_lm_head);
        let head = head_caps(&st, &cfg, &which)?;
        // The streamer keys the entire stem by its block list, not individual matrices.
        if heads.insert(which) {
            host_bytes += crate::host_layout::mapped_blocks(&head);
        }
        host_bytes += crate::host_layout::mapped_blocks(&plan.block_caps);
        let weight_bytes = if cpu {
            0
        } else {
            head.iter()
                .chain(&plan.block_caps)
                .map(|&n| align(n))
                .sum()
        };
        // The packed encodings determine activation precision only after loading.
        let layout = |fp32| opts.workspace(&plan.local_cfg, plan.tp, fp32).total_bytes;
        let workspace_bytes = align(layout(true).max(layout(false)));
        let kv_bytes = align(kv_capacity(plan.layers.len(), plan.layer_kv_stride_elems));
        if cpu {
            host_bytes += workspace_bytes + kv_bytes;
        }
        devices.push(RankEstimate {
            weight_bytes,
            // CUDA reserves 32 or 64 MiB for cuBLASLt depending on the final budget.
            library_bytes: if cpu { 0 } else { align(64 << 20) },
            workspace_bytes,
            kv_bytes,
            communication_bytes: comm.map_or(0, |sizes| sizes.map(align).iter().sum()),
        });
    }
    Ok(GenerationEstimate {
        host_bytes,
        devices,
    })
}
