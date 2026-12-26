//! What a checkpoint tells the planner of its sequence split before it is loaded.

mod support;

use anyhow::Result;
use dinkster_hal::{BackendKind, CudaBackend};
use dinkster_models::flux::FluxEngine;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::unified::{DiffusionModel, UnifiedFluxModel, UnifiedWanModel};
use dinkster_models::wan::WanEngine;
use support::{write_tiny_flux, write_tiny_wan, HEADS};

/// The heads `weights` state for their sequence split, read from the checkpoint's header.
fn stated(weights: WeightSpec) -> Result<Option<usize>> {
    Ok(weights.sampling()?.expect("the weights sample").sequence_heads)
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
    assert_eq!(stated(WeightSpec::WanDiffusion { path: wan.clone() })?, Some(HEADS));
    let animate = write_tiny_wan("animate", &["face_adapter.fuser_blocks.0.linear1_kv.weight"]);
    assert_eq!(stated(WeightSpec::WanDiffusion { path: animate.clone() })?, None);

    let flux = write_tiny_flux("flux-heads");
    let loaded = UnifiedFluxModel::new(backend.clone(), FluxEngine::load(&backend, &flux)?);
    assert_eq!(loaded.sequence_heads(), Some(HEADS));
    assert_eq!(stated(WeightSpec::Flux1Diffusion { path: flux.clone() })?, Some(HEADS));

    for path in [wan, animate, flux] {
        std::fs::remove_file(path)?;
    }
    Ok(())
}
