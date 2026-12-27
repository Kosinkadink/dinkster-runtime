//! What a checkpoint tells the planner of its sequence split before it is loaded.

mod support;

use anyhow::Result;
use dinkster_hal::{BackendKind, CudaBackend};
use dinkster_models::flux::FluxEngine;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::qwen_image::QwenImageEngine;
use dinkster_models::unified::{
    select_ranks, sequence_config, DiffusionModel, RankRequest, SamplingStrategy, UnifiedFluxModel,
    UnifiedQwenImageModel, UnifiedWanModel,
};
use dinkster_models::wan::WanEngine;
use std::path::Path;
use support::{
    write_fp8_wan_header, write_tiny_flux, write_tiny_qwen_image, write_tiny_wan, write_wan_header,
    HEADS,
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

/// The planner reads, before anything is loaded, whether the ranks of a sequence split
/// would each round activations on a scale of their own: a checkpoint of FP8 matrices
/// that stores no activation scale says so, and one that stores them, or stores full
/// precision, does not.
#[test]
fn a_checkpoint_states_whether_its_split_ranks_round_by_the_rows_they_hold() -> Result<()> {
    let rounds = |path: &Path| -> Result<bool> {
        let weights = WeightSpec::WanDiffusion { path: path.to_path_buf() };
        Ok(weights.planned(None)?.1.expect("the weights sample").rounds_by_share)
    };
    let by_call = write_fp8_wan_header("fp8-by-call", false);
    let stored = write_fp8_wan_header("fp8-stored", true);
    let full = write_wan_header("full-precision", support::DIM);
    assert!(rounds(&by_call)?);
    assert!(!rounds(&stored)?);
    assert!(!rounds(&full)?);
    assert_eq!(stated(&by_call)?, Some(HEADS));
    for path in [by_call, stored, full] {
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
                rounds_by_share: false,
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
