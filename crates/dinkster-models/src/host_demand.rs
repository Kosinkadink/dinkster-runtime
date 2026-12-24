//! What running a model needs on the host, read from its checkpoint.
//!
//! A caller names the weights it is about to run (`WeightSpec`); the sizes and the
//! arithmetic stay here. A model family is added with one variant and one arm of
//! `WeightSpec::demand`, which returns the family's own layout.
use crate::autoencoder_kl::AutoencoderKlEngine;
use crate::dit_control::MiniMaxH3FunControlEngine;
use crate::flux::FluxEngine;
use crate::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use crate::minimax_h3::{lora_host_capacity, MiniMaxH3Model};
use crate::minimax_video_vae::MiniMaxVideoVaeDecoder;
use crate::minimax_video_vae_encode::MiniMaxVideoVaeFrameEncoder;
use crate::qwen3_vl::Qwen3VlEncoder;
use crate::qwen3_vl_vision::Qwen3VlVisionTower;
use crate::text_encoders::{ClipTextEngine, T5EncoderEngine};
use crate::unified::DiffusionFamilyKind;
use anyhow::{ensure, Result};
use dinkster_nn::window_plan::FamilyMediaDescriptor;
use serde::Deserialize;
use std::path::PathBuf;

/// The host layout of weights that are about to run, with none of them on a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    /// Checkpoint bytes read once for a sampling schedule the model has not run: all of
    /// them, and the largest that is read at a time.
    pub schedule: (usize, usize),
}

impl HostDemand {
    /// Weights that run in one call: their sizes add, and they pack one block at a time.
    pub fn beside(self, other: Self) -> Self {
        Self {
            total: self.total + other.total,
            streamed: self.streamed + other.streamed,
            largest: self.largest.max(other.largest),
            per_rank: self.per_rank + other.per_rank,
            factors: self.factors + other.factors,
            transient: self.transient + other.transient,
            schedule: (
                self.schedule.0 + other.schedule.0,
                self.schedule.1.max(other.schedule.1),
            ),
        }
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
    #[serde(rename = "qwen3_vl.text")]
    Qwen3VlText { path: PathBuf },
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
}

const H3_LATENT_CHANNELS: usize = 24;
/// Bytes of control activations a rank keeps for each 2x2 patch of the sampled latent.
const H3_CONTROL_ROW_BYTES: usize = 196 * 4;

impl WeightSpec {
    pub fn demand(&self) -> Result<HostDemand> {
        Ok(match self {
            Self::H3Diffusion { path, adapters, controls, windowed } => {
                let (total, projections, projection, streamed, largest) =
                    MiniMaxH3Model::host_weight_capacity(path)?;
                let mut demand = HostDemand {
                    total,
                    streamed,
                    largest,
                    schedule: (projections, projection),
                    ..Default::default()
                };
                for adapter in adapters {
                    demand.factors += lora_host_capacity(adapter)?;
                }
                // A rank keeps the rows of every control, and one buffer the largest
                // hint crop or modulation fits in.
                let mut scratch = 0;
                for control in controls {
                    let [frames, height, width] = control.latent;
                    ensure!(frames > 0 && height > 0 && width > 0, "Invalid control latent shape");
                    let (size, blocks, block, modulation) =
                        MiniMaxH3FunControlEngine::host_capacity(&control.path)?;
                    let hint = H3_LATENT_CHANNELS * frames * height * width * size_of::<f32>();
                    demand.total += size + hint;
                    demand.streamed += blocks;
                    demand.largest = demand.largest.max(block);
                    demand.per_rank +=
                        frames * height.div_ceil(2) * width.div_ceil(2) * H3_CONTROL_ROW_BYTES;
                    scratch = scratch.max(modulation.max(if *windowed { hint } else { 0 }));
                }
                demand.per_rank += scratch;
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
            Self::H3AudioDecoder { path, steps } => {
                ensure!(*steps > 0, "Invalid audio latent length");
                let (total, streamed, largest) = MiniMaxAudioVaeDecoder::host_weight_capacity(path)?;
                // Input copy, permuted latent, planar download, interleaved result and
                // caller output.
                let transient = steps * 2 * (2 * 32 + 3 * 800) * 4;
                HostDemand { total, streamed, largest, transient, ..Default::default() }
            }
            Self::Qwen3VlText { path } => {
                let (total, streamed, largest) = Qwen3VlEncoder::host_weight_capacity(path)?;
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
                let (total, streamed, largest) = FluxEngine::host_weight_capacity(path)?;
                HostDemand {
                    total,
                    streamed,
                    largest,
                    ..Default::default()
                }
            }
        })
    }
}

/// What choosing a sample's ranks reads of a diffusion model before it is loaded.
pub struct SamplingTraits {
    pub family: DiffusionFamilyKind,
    pub media: FamilyMediaDescriptor,
    /// The call attaches controls to the model.
    pub controlled: bool,
}

impl WeightSpec {
    /// The traits of the diffusion model these weights sample with, or `None` for
    /// weights that do not sample.
    pub fn sampling(&self) -> Option<SamplingTraits> {
        let (family, media, controlled) = match self {
            Self::H3Diffusion { controls, .. } => (
                DiffusionFamilyKind::MiniMaxH3,
                FamilyMediaDescriptor::minimax_h3_av(),
                !controls.is_empty(),
            ),
            Self::Flux1Diffusion { .. } => {
                (DiffusionFamilyKind::Flux1, FamilyMediaDescriptor::flux_mmdit(), false)
            }
            _ => return None,
        };
        Some(SamplingTraits { family, media, controlled })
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
            schedule: (0, 0),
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
        let both = encoder.beside(vae);
        assert_eq!((both.total, both.streamed, both.largest, both.transient), (130, 110, 40, 3));
        assert_eq!(both.required(1, 0, 0, 0), (20 + 40 + 3, false));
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
        assert_eq!(controls[0].latent, [5, 30, 52]);
        assert!(serde_json::from_str::<WeightSpec>(r#"{"kind": "unknown", "path": "x"}"#).is_err());
    }
}
