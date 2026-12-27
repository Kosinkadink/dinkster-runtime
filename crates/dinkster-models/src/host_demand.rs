//! What running a model needs on the host, read from its checkpoint.
//!
//! A caller names the weights it is about to run (`WeightSpec`); the sizes stay with the
//! code that allocates them. A model family is added with one variant and one arm of
//! `WeightSpec::demand`, which returns the layout the family's own code works out.
use crate::autoencoder_kl::AutoencoderKlEngine;
use crate::dit_control::MiniMaxH3FunControlEngine;
use crate::flux::FluxEngine;
use crate::llm::Qwen3LlmWorkgroup;
use crate::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use crate::minimax_h3::MiniMaxH3Model;
use crate::minimax_video_vae::MiniMaxVideoVaeDecoder;
use crate::minimax_video_vae_encode::MiniMaxVideoVaeFrameEncoder;
use crate::qwen3_vl::Qwen3VlEncoder;
use crate::qwen_image::QwenImageEngine;
use crate::qwen3_vl_vision::Qwen3VlVisionTower;
use crate::text_encoders::{ClipTextEngine, T5EncoderEngine};
use crate::unified::DiffusionFamilyKind;
use crate::wan::WanEngine;
use crate::wan_vae::WanVaeEngine;
use anyhow::{ensure, Context, Result};
use dinkster_nn::shared_host::DiskSourceStamp;
use dinkster_nn::window_plan::FamilyMediaDescriptor;
use serde::Deserialize;
use std::path::PathBuf;

/// The sampling schedule of a call, as its caller names it.
#[derive(Clone, Copy)]
pub struct SampleSchedule<'a> {
    pub steps: usize,
    pub sampler: &'a str,
}

/// Rows that weights compute from their checkpoint for a call and that a store keeps
/// (`dinkster_nn::computed_store`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedDemand {
    /// The store: the kind of row, and the checkpoint the rows are computed from.
    pub kind: &'static str,
    pub source: DiskSourceStamp,
    /// The rows the call will ask for. None when the call names no schedule.
    pub keys: Vec<u64>,
    /// Host bytes of one row, as the store allocates it.
    pub row_bytes: usize,
    /// Checkpoint bytes read once to compute rows the store lacks: all of them, and the
    /// largest that is read at a time.
    pub staging: (usize, usize),
}

/// The host layout of weights that are about to run, with none of them on a device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostDemand {
    /// Everything kept on the host while the model runs.
    pub total: usize,
    /// The part of `total` in blocks that a device holds instead when it has room, and
    /// that is read from the checkpoint a block at a time when it has not.
    pub streamed: usize,
    /// The largest such block: what one rank packs at a time.
    pub largest: usize,
    /// What each rank keeps for itself beside the shared weights.
    pub per_rank: usize,
    /// Adapter factors, which each rank also keeps for itself and which stay with the
    /// model between calls.
    pub factors: usize,
    /// Host bytes one call uses and returns.
    pub transient: usize,
    /// Host bytes of the control hints the call's sampler copies from the caller for the
    /// weights: one copy of each hint for all ranks, made when the call samples and let
    /// go when it returns. No part of `total`: no weight copy stands in for a hint.
    pub hints: usize,
    /// Rows the weights compute for the call beside all of the above.
    pub computed: Vec<ComputedDemand>,
}

impl HostDemand {
    /// Weights that run in one call: their sizes add, and they pack one block at a time.
    /// Sizes a caller states, such as a hint's, can add up to no size at all.
    pub fn beside(mut self, other: Self) -> Result<Self> {
        self.computed.extend(other.computed);
        let sum = |a: usize, b: usize| a.checked_add(b).context("The weights of a call add up to no size");
        Ok(Self {
            total: sum(self.total, other.total)?,
            streamed: sum(self.streamed, other.streamed)?,
            largest: self.largest.max(other.largest),
            per_rank: sum(self.per_rank, other.per_rank)?,
            factors: sum(self.factors, other.factors)?,
            transient: sum(self.transient, other.transient)?,
            hints: sum(self.hints, other.hints)?,
            computed: self.computed,
        })
    }

    /// Checkpoint bytes read once to compute rows no store has: all of them, and the
    /// largest that is read at a time.
    pub fn staging(&self) -> (usize, usize) {
        self.computed.iter().fold((0, 0), |(total, largest), rows| {
            (total + rows.staging.0, largest.max(rows.staging.1))
        })
    }

    /// Host bytes kept while `ranks` run, with nothing on a device.
    pub fn persistent(&self, ranks: usize) -> usize {
        self.total + ranks * (self.per_rank + self.factors)
    }

    /// Host bytes `ranks` must be able to allocate to run, and whether that figure counts
    /// on the weight copies the host already has.
    ///
    /// `held_weights` and `held_factors` are the copies the host has of the weights and
    /// of the ranks' adapter factors, and `rows` are bytes the run adds that no checkpoint
    /// block holds. A run never needs more than the bytes outside the streamed blocks and
    /// one block for each rank: the rest is read again as it is used. When that is the
    /// smaller figure, the weight copies are not counted on and may give way before the
    /// run starts. Factors the host has are always counted on.
    pub fn required(
        &self,
        ranks: usize,
        held_weights: usize,
        held_factors: usize,
        rows: usize,
    ) -> (usize, bool) {
        let size = self.persistent(ranks) - held_factors.min(ranks * self.factors);
        let missing = size.saturating_sub(held_weights) + rows;
        let floor = size - self.streamed + rows + ranks * self.largest;
        (missing.min(floor) + self.transient, missing <= floor)
    }
}

/// One MiniMax H3 control patch applied to a sampled video of `latent` frames, height
/// and width.
#[derive(Deserialize)]
pub struct H3ControlSpec {
    pub path: PathBuf,
    pub latent: [usize; 3],
    /// Channels of the hint the call hands the patch: 24, the control latent alone, unless
    /// this names 49, the control latent with its visibility mask and the masked video.
    pub channels: Option<usize>,
}

/// Weights a caller is about to run, by family and role.
#[derive(Deserialize)]
#[serde(tag = "kind")]
pub enum WeightSpec {
    #[serde(rename = "minimax_h3.diffusion")]
    H3Diffusion {
        path: PathBuf,
        #[serde(default)]
        adapters: Vec<PathBuf>,
        #[serde(default)]
        controls: Vec<H3ControlSpec>,
        /// Sampled in context windows, which crop each control hint for every rank.
        #[serde(default)]
        windowed: bool,
    },
    #[serde(rename = "minimax_h3.frame_encoder")]
    H3FrameEncoder { path: PathBuf },
    #[serde(rename = "minimax_h3.video_decoder")]
    H3VideoDecoder { path: PathBuf, latent: [usize; 3] },
    #[serde(rename = "minimax_h3.audio_decoder")]
    H3AudioDecoder { path: PathBuf, steps: usize },
    /// A Qwen3-VL language model that encodes text. `tp_ranks` is how many tensor
    /// parallel ranks the call loads it as, each of which packs its own share of every
    /// layer; without it the call loads the encoder whole or as the stages of a pipeline,
    /// which between them keep each layer once.
    #[serde(rename = "qwen3_vl.text")]
    Qwen3VlText { path: PathBuf, tp_ranks: Option<usize> },
    #[serde(rename = "qwen3_vl.vision")]
    Qwen3VlVision { path: PathBuf },
    #[serde(rename = "clip.text")]
    ClipText { path: PathBuf },
    #[serde(rename = "t5.text")]
    T5Text { path: PathBuf },
    #[serde(rename = "autoencoder_kl.decoder")]
    AutoencoderKlDecoder { path: PathBuf, latent: [usize; 3] },
    #[serde(rename = "flux1.diffusion")]
    Flux1Diffusion { path: PathBuf },
    #[serde(rename = "qwen_image.diffusion")]
    QwenImageDiffusion { path: PathBuf },
    /// The Qwen2.5-VL language model of Qwen-Image, with `tp_ranks` as for
    /// `qwen3_vl.text`.
    #[serde(rename = "qwen25_vl.text")]
    Qwen25VlText { path: PathBuf, tp_ranks: Option<usize> },
    /// A Qwen3 language model that generates text, with `tp_ranks` as for
    /// `qwen3_vl.text`.
    #[serde(rename = "qwen3_llm.generation")]
    Qwen3LlmGeneration { path: PathBuf, tp_ranks: Option<usize> },
    #[serde(rename = "wan.diffusion")]
    WanDiffusion { path: PathBuf },
    /// A Wan VAE that decodes a latent of `latent` frames, height and width.
    #[serde(rename = "wan.video_decoder")]
    WanVideoDecoder { path: PathBuf, latent: [usize; 3] },
}

/// The bytes a rank maps to keep `weights` whole on its device: every block it would
/// otherwise read again each step, and its own adapter factors. With them, the traits of
/// each diffusion model among the weights. Neither depends on a schedule: rows computed
/// for one stay on the host. A call's devices are chosen from this figure and it samples
/// with it (`RankBudgets::whole`).
pub fn whole_on_device(weights: &[WeightSpec]) -> Result<(usize, Vec<SamplingTraits>)> {
    let (mut whole, mut sampled) = (0usize, Vec::new());
    for weights in weights {
        let (demand, traits) = weights.planned(None)?;
        whole = whole.checked_add(demand.streamed + demand.factors).context("Invalid weight sizes")?;
        sampled.extend(traits);
    }
    Ok((whole, sampled))
}

impl WeightSpec {
    /// The host layout of the weights, and the rows they compute for a call that samples
    /// `schedule`.
    pub fn demand(&self, schedule: Option<SampleSchedule>) -> Result<HostDemand> {
        Ok(self.planned(schedule)?.0)
    }

    /// `demand`, with the traits of the diffusion model the weights sample with, or
    /// `None` for weights that do not sample. Both are read from one opening of the
    /// checkpoint: Flux, Qwen-Image and Wan state the attention heads of their sequence
    /// splits there, and each of the four what its split does if its ranks round by
    /// the rows they hold.
    pub fn planned(
        &self,
        schedule: Option<SampleSchedule>,
    ) -> Result<(HostDemand, Option<SamplingTraits>)> {
        let (mut sequence_heads, mut share_rounding) = (None, None);
        let demand = match self {
            Self::H3Diffusion { path, adapters, controls, windowed } => {
                let (mut demand, by_share) = MiniMaxH3Model::host_demand(path, adapters, schedule)?;
                share_rounding = by_share;
                // The sampler copies the hint of every control once. A rank keeps the rows
                // of every control, and one buffer that the largest hint crop or
                // modulation fits in.
                let mut buffer = 0;
                for control in controls {
                    let (weights, scratch) = MiniMaxH3FunControlEngine::host_demand(
                        &control.path,
                        control.latent,
                        control.channels,
                        *windowed,
                    )?;
                    demand = demand.beside(weights)?;
                    buffer = buffer.max(scratch);
                }
                demand.per_rank =
                    demand.per_rank.checked_add(buffer).context("Invalid control hint size")?;
                demand
            }
            Self::H3FrameEncoder { path } => {
                let (total, block) = MiniMaxVideoVaeFrameEncoder::host_weight_capacity(path)?;
                HostDemand { total, streamed: block, largest: block, ..Default::default() }
            }
            Self::H3VideoDecoder { path, latent: [frames, height, width] } => {
                let (total, streamed, largest, transient) =
                    MiniMaxVideoVaeDecoder::host_weight_capacity(path, *frames, *height, *width)?;
                HostDemand { total, streamed, largest, transient, ..Default::default() }
            }
            Self::H3AudioDecoder { path, steps } => MiniMaxAudioVaeDecoder::host_demand(path, *steps)?,
            Self::Qwen3VlText { path, tp_ranks } | Self::Qwen25VlText { path, tp_ranks } => {
                ensure!(*tp_ranks != Some(1), "tp_ranks names two tensor parallel ranks or more");
                let (total, streamed, largest) =
                    Qwen3VlEncoder::host_weight_capacity_of_ranks(path, tp_ranks.unwrap_or(1))?;
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::Qwen3LlmGeneration { path, tp_ranks } => {
                ensure!(*tp_ranks != Some(1), "tp_ranks names two tensor parallel ranks or more");
                let (total, streamed, largest) =
                    Qwen3LlmWorkgroup::host_weight_capacity_of_ranks(path, tp_ranks.unwrap_or(1))?;
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::Qwen3VlVision { path } => {
                let (total, streamed, largest) = Qwen3VlVisionTower::host_weight_capacity(path)?;
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::ClipText { path } => {
                let (total, streamed, largest) = ClipTextEngine::host_weight_capacity(path)?;
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::T5Text { path } => {
                let (total, streamed, largest) = T5EncoderEngine::host_weight_capacity(path)?;
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::AutoencoderKlDecoder { path, latent } => {
                let (total, streamed, largest, transient) = AutoencoderKlEngine::host_weight_capacity(path, *latent)?;
                HostDemand { total, streamed, largest, transient, ..Default::default() }
            }
            Self::Flux1Diffusion { path } => {
                let ((total, streamed, largest), heads, by_share) = FluxEngine::host_plan(path)?;
                (sequence_heads, share_rounding) = (Some(heads), by_share);
                HostDemand {
                    total,
                    streamed,
                    largest,
                    ..Default::default()
                }
            }
            Self::QwenImageDiffusion { path } => {
                let ((total, streamed, largest), heads, by_share) =
                    QwenImageEngine::host_plan(path)?;
                (sequence_heads, share_rounding) = (Some(heads), by_share);
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::WanDiffusion { path } => {
                let ((total, streamed, largest), heads, by_share) = WanEngine::host_plan(path)?;
                (sequence_heads, share_rounding) = (heads, by_share);
                HostDemand { total, streamed, largest, ..Default::default() }
            }
            Self::WanVideoDecoder { path, latent } => {
                let (total, streamed, largest, transient) = WanVaeEngine::host_weight_capacity(path, *latent)?;
                HostDemand { total, streamed, largest, transient, ..Default::default() }
            }
        };
        let (family, media, controlled) = match self {
            Self::H3Diffusion { controls, .. } => {
                sequence_heads = Some(crate::minimax_h3::NUM_HEADS);
                let media = FamilyMediaDescriptor::minimax_h3_av();
                (DiffusionFamilyKind::MiniMaxH3, media, !controls.is_empty())
            }
            Self::Flux1Diffusion { .. } => {
                (DiffusionFamilyKind::Flux1, FamilyMediaDescriptor::flux_mmdit(), false)
            }
            Self::QwenImageDiffusion { .. } => {
                (DiffusionFamilyKind::QwenImage, FamilyMediaDescriptor::qwen_image_mmdit(), false)
            }
            Self::WanDiffusion { .. } => {
                (DiffusionFamilyKind::Wan, FamilyMediaDescriptor::wan_video_dit(), false)
            }
            _ => return Ok((demand, None)),
        };
        let traits = SamplingTraits { family, media, sequence_heads, share_rounding, controlled };
        Ok((demand, Some(traits)))
    }
}

/// What choosing a sample's ranks reads of a diffusion model before it is loaded.
pub struct SamplingTraits {
    pub family: DiffusionFamilyKind,
    pub media: FamilyMediaDescriptor,
    /// Attention heads the model's sequence split divides among ranks, if it has one.
    pub sequence_heads: Option<usize>,
    /// What the checkpoint gets of a sequence split when its ranks would round by the
    /// rows each holds, and `None` when they would not.
    pub share_rounding: Option<crate::unified::ShareRounding>,
    /// The call attaches controls to the model.
    pub controlled: bool,
}

impl WeightSpec {
    /// How many tensor parallel ranks the call declared a language model for, or `None`
    /// for one declared whole and for weights that are not split this way.
    pub fn tp_ranks(&self) -> Option<usize> {
        match self {
            Self::Qwen3VlText { tp_ranks, .. }
            | Self::Qwen25VlText { tp_ranks, .. }
            | Self::Qwen3LlmGeneration { tp_ranks, .. } => *tp_ranks,
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_requires_what_is_missing_up_to_the_unstreamed_bytes_and_one_block_a_rank() {
        let demand = HostDemand {
            total: 100,
            streamed: 80,
            largest: 30,
            per_rank: 5,
            factors: 4,
            transient: 7,
            // A hint is no part of what the weights keep or the ranks must allocate for them.
            hints: 1000,
            computed: Vec::new(),
        };
        // Two ranks keep 118 bytes in all, 38 of them outside the blocks.
        assert_eq!(demand.persistent(2), 118);
        // Nearly everything is on the host already: only the missing bytes are needed,
        // and the copies they are measured against must stay.
        assert_eq!(demand.required(2, 106, 0, 0), (12 + 7, true));
        // A cold host reads blocks as it goes: the bytes outside them and a block a rank.
        assert_eq!(demand.required(2, 0, 0, 0), (38 + 2 * 30 + 7, false));
        assert_eq!(demand.required(1, 0, 0, 0), (29 + 30 + 7, false));
        // Factors the ranks hold are not allocated again, up to what the adapters need.
        assert_eq!(demand.required(2, 0, 6, 0), (32 + 2 * 30 + 7, false));
        assert_eq!(demand.required(2, 0, 50, 0), (30 + 2 * 30 + 7, false));
        // Rows no block holds are kept: they raise what is missing and the ceiling alike.
        assert_eq!(demand.required(1, 0, 0, 9), (29 + 9 + 30 + 7, false));
        assert_eq!(demand.required(1, 50, 0, 9), (59 + 9 + 7, true));
    }

    #[test]
    fn weights_that_run_together_add_up_and_pack_one_block_at_a_time() {
        let encoder = HostDemand { total: 90, streamed: 70, largest: 20, ..Default::default() };
        let vae = HostDemand {
            total: 40,
            streamed: 40,
            largest: 40,
            transient: 3,
            ..Default::default()
        };
        let hinted = || HostDemand { per_rank: 2, hints: 11, ..Default::default() };
        let both = encoder.beside(vae).unwrap().beside(hinted()).unwrap().beside(hinted()).unwrap();
        assert_eq!((both.total, both.streamed, both.largest, both.transient), (130, 110, 40, 3));
        assert_eq!((both.per_rank, both.hints), (4, 22));
        assert_eq!(both.required(1, 0, 0, 0), (20 + 4 + 40 + 3, false));
        // Sizes a caller states can add up to more than any size.
        let huge = || HostDemand { hints: usize::MAX / 2 + 1, ..Default::default() };
        assert!(huge().beside(huge()).is_err());
    }

    #[test]
    fn a_caller_names_weights_without_sizes() {
        let spec: WeightSpec = serde_json::from_str(
            r#"{"kind": "minimax_h3.diffusion", "path": "h3.safetensors",
                "controls": [{"path": "fun.safetensors", "latent": [5, 30, 52]}]}"#,
        )
        .unwrap();
        let WeightSpec::H3Diffusion { adapters, controls, windowed, .. } = spec else {
            panic!("parsed another kind");
        };
        assert!(adapters.is_empty() && !windowed);
        assert_eq!((controls[0].latent, controls[0].channels), ([5, 30, 52], None));
        assert!(serde_json::from_str::<WeightSpec>(r#"{"kind": "unknown", "path": "x"}"#).is_err());
    }
}
