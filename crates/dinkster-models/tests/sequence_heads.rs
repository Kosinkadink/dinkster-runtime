//! What a checkpoint tells the planner of its sequence split before it is loaded.

mod support;

use anyhow::Result;
use dinkster_hal::{BackendKind, CudaBackend};
use dinkster_models::flux::FluxEngine;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::qwen_image::QwenImageEngine;
use dinkster_models::unified::{
    select_ranks, sequence_config, DiffusionModel, RankRequest, SamplingStrategy, ShareRounding,
    UnifiedFluxModel, UnifiedQwenImageModel, UnifiedWanModel,
};
use dinkster_models::wan::WanEngine;
use std::path::Path;
use support::{
    write_fp8_flux_header, write_fp8_qwen_image_header, write_fp8_wan_header, write_tiny_flux,
    write_tiny_qwen_image, write_tiny_wan, write_wan_header, DIM, HEADS, IMAGE_CHANNELS,
    LATENT_CHANNELS,
};

/// The heads `weights` state for their sequence split, read with their host layout from
/// one opening of the checkpoint.
fn heads(weights: WeightSpec) -> Result<Option<usize>> {
    Ok(weights.planned(None)?.1.expect("the weights sample").sequence_heads)
}

/// The heads the Wan checkpoint at `path` states.
fn stated(path: &Path) -> Result<Option<usize>> {
    heads(WeightSpec::WanDiffusion { path: path.to_path_buf() })
}

/// The planner reads a checkpoint's head count before anything is loaded. It is the count
/// the loaded model states, and a Wan checkpoint with modules a split cannot run states
/// none.
#[test]
fn a_checkpoint_states_the_heads_its_sequence_split_divides() -> Result<()> {
    let backend = CudaBackend::open_kind(BackendKind::Cpu, 0, usize::MAX)?;

    let wan = write_tiny_wan("wan-heads", &[]);
    let loaded = UnifiedWanModel::new(backend.clone(), WanEngine::load(&backend, &wan)?);
    assert_eq!(loaded.sequence_heads(), Some(HEADS));
    assert_eq!(stated(&wan)?, Some(HEADS));
    let animate = write_tiny_wan("animate", &["face_adapter.fuser_blocks.0.linear1_kv.weight"]);
    assert_eq!(stated(&animate)?, None);

    let flux = write_tiny_flux("flux-heads", HEADS);
    let loaded = UnifiedFluxModel::new(backend.clone(), FluxEngine::load(&backend, &flux)?);
    assert_eq!(loaded.sequence_heads(), Some(HEADS));
    assert_eq!(heads(WeightSpec::Flux1Diffusion { path: flux.clone() })?, Some(HEADS));

    let qwen_image = write_tiny_qwen_image("qwen-image-heads", HEADS);
    let engine = QwenImageEngine::load(&backend, &qwen_image)?;
    let loaded = UnifiedQwenImageModel::new(backend.clone(), engine);
    assert_eq!(loaded.sequence_heads(), Some(HEADS));
    let weights = WeightSpec::QwenImageDiffusion { path: qwen_image.clone() };
    assert_eq!(heads(weights)?, Some(HEADS));

    for path in [wan, animate, flux, qwen_image] {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

/// The planner reads, before anything is loaded, what a sequence split of the checkpoint
/// does when its ranks would each round activations on a scale of their own. A checkpoint
/// of FP8 matrices that stores no activation scale is such a one; one that stores them,
/// or stores full precision, is not. Qwen-Image and the 14B text-to-video Wan get a head
/// split that says so; every other model gets no sequence split.
#[test]
fn a_checkpoint_states_what_its_split_does_when_ranks_round_by_the_rows_they_hold() -> Result<()> {
    use ShareRounding::{HeadSplitReported, Refused};
    let rounding = |weights: WeightSpec| -> Result<Option<ShareRounding>> {
        Ok(weights.planned(None)?.1.expect("the weights sample").share_rounding)
    };
    let wan = |path: &Path| rounding(WeightSpec::WanDiffusion { path: path.to_path_buf() });
    let fp8 = |name: &str, width, reads, scales| write_fp8_wan_header(name, width, reads, scales);

    let tiny = fp8("fp8-tiny", DIM, LATENT_CHANNELS, false);
    let stored = fp8("fp8-stored", DIM, LATENT_CHANNELS, true);
    let full = write_wan_header("full-precision", DIM);
    assert_eq!(wan(&tiny)?, Some(Refused));
    assert_eq!(wan(&stored)?, None);
    assert_eq!(wan(&full)?, None);
    assert_eq!(stated(&tiny)?, Some(HEADS));

    // The 14B text-to-video Wan is 5120 wide and reads the 16 channels it predicts. One
    // that reads an image beside them, or is another width, is another model.
    let shown = fp8("fp8-14b", 5120, LATENT_CHANNELS, false);
    let image = fp8("fp8-14b-image", 5120, LATENT_CHANNELS + IMAGE_CHANNELS, false);
    let small = fp8("fp8-5b", 3072, LATENT_CHANNELS, false);
    assert_eq!(wan(&shown)?, Some(HeadSplitReported));
    assert_eq!(wan(&image)?, Some(Refused));
    assert_eq!(wan(&small)?, Some(Refused));

    let qwen_image = write_fp8_qwen_image_header("fp8-qwen-image");
    let flux = write_fp8_flux_header("fp8-flux");
    let weights = WeightSpec::QwenImageDiffusion { path: qwen_image.clone() };
    assert_eq!(rounding(weights)?, Some(HeadSplitReported));
    assert_eq!(rounding(WeightSpec::Flux1Diffusion { path: flux.clone() })?, Some(Refused));

    for path in [tiny, stored, full, shown, image, small, qwen_image, flux] {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

/// Wan publishes three widths, of 12, 24 and 40 heads, and a model of each width loads
/// with the heads its checkpoint stated. A split that divides heads runs on a device
/// count that divides them and is refused for one that does not, when the sample is
/// planned. A split that divides tokens runs on any count.
#[test]
fn the_planner_gives_each_wan_width_the_ranks_its_heads_divide_among() -> Result<()> {
    let backend = CudaBackend::open_kind(BackendKind::Cpu, 0, usize::MAX)?;
    for (width, heads) in [(1536, 12), (3072, 24), (5120, 40)] {
        // One block of zeros, read where the file maps them.
        let path = write_wan_header(&format!("width-{width}"), width);
        assert_eq!(stated(&path)?, Some(heads));
        let loaded = WanEngine::load(&backend, &path)?;
        assert_eq!((loaded.num_heads(), loaded.sequence_heads()), (heads, Some(heads)));
        drop(loaded);
        std::fs::remove_file(path)?;

        let plan = |strategy: &str, offered: usize| {
            let request = RankRequest {
                requested: SamplingStrategy::parse(strategy)?,
                sequence_heads: Some(heads),
                share_rounding: None,
                steps: 20,
                cfg: 1.0,
                has_negative: false,
                windows: None,
                controlled: false,
                splits_blocks: false,
            };
            let selection = select_ranks(&request, offered, None, |_, _| true)?;
            sequence_config(selection.mode, selection.ranks())
        };
        for count in 2..=8 {
            let exact = plan(&format!("exact:{count}:require:sequence"), 8);
            match exact {
                Ok(config) => {
                    assert_eq!((config.ulysses_degree, config.ring_degree), (count, 1));
                    assert_eq!(heads % count, 0, "{heads} heads were divided among {count} ranks");
                }
                Err(refused) => {
                    assert_ne!(heads % count, 0, "{count} ranks of {heads} heads: {refused:#}");
                    assert!(refused.to_string().contains(&format!("{heads} attention heads")));
                }
            }
            let ring = plan(&format!("exact:{count}:require:ring"), 8)?;
            assert_eq!((ring.ulysses_degree, ring.ring_degree), (1, count));
        }
        // Without an exact count the split takes the most devices its heads divide among.
        let most = plan("sequence", 7)?.ulysses_degree;
        assert_eq!(most, (2..=7).rev().find(|count| heads % count == 0).unwrap());
    }
    Ok(())
}
