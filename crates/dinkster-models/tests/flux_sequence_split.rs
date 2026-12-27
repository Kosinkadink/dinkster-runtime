//! A Flux prediction whose text and image tokens are divided among ranks is the prediction
//! of one rank, whether or not they divide evenly.
//!
//! The ranks share one device, so this file is a process of its own with one test.

mod support;

use anyhow::Result;
use dinkster_models::flux::FluxEngine;
use dinkster_models::unified::{
    ConditioningBuffer, DiffusionConditioning, DiffusionModel, DiffusionTensorShape,
    UnifiedFluxModel,
};
use dinkster_nn::Usp2dConfig;
use support::{values, LATENT_CHANNELS, POOLED_DIM, SPLIT_HEADS, TEXT_DIM};

#[test]
fn a_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_flux("split", SPLIT_HEADS);
    let rank = || -> Result<UnifiedFluxModel> {
        let backend = support::rank_device()?;
        Ok(UnifiedFluxModel::new(backend.clone(), FluxEngine::load(&backend, &path)?))
    };
    let mut ranks = [rank()?, rank()?, rank()?, rank()?];
    let prompt = |text_tokens: usize| {
        let text = values(text_tokens * TEXT_DIM, 11);
        let mut cond = DiffusionConditioning::new(text, 1, text_tokens, TEXT_DIM);
        cond.pooled_f32 = Some(ConditioningBuffer::shared(values(POOLED_DIM, 5)));
        cond.guidance = Some(3.5);
        cond
    };
    support::uneven_shares_match_one_rank(4, prompt, |config, latent, shape, cond| {
        let Some(config) = config else {
            ranks[0].backend().bind_thread();
            return ranks[0].forward_raw_host_f32(latent, shape, &[0.637], cond, (0., 0.), None);
        };
        let mut ranks: Vec<&mut UnifiedFluxModel> =
            ranks[..config.world_size()].iter_mut().collect();
        let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
        let tokens = cond.s_txt + shape.h.div_ceil(2) * shape.w.div_ceil(2);
        let clique = support::clique(backends, config, tokens, SPLIT_HEADS)?;
        UnifiedFluxModel::forward_sequence_f32(&mut ranks, &clique, config, latent, shape, &[0.637], cond)
    })?;

    // Ranks that were parked take their scratch from weights that fill their devices,
    // for BF16 and FP8 transfers.
    let cond = prompt(38);
    let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, 26, 22);
    let latent = values(shape.c * shape.h * shape.w, 3);
    for fp8 in [false, true] {
        let config = Usp2dConfig::new(1, 2, fp8)?;
        let backends = ranks[..2].iter().map(|rank| rank.backend().clone()).collect();
        let clique = support::clique(backends, config, 38 + 13 * 11, SPLIT_HEADS)?;
        support::a_split_takes_its_scratch_from_weights(&mut ranks[..2], |ranks| {
            let mut ranks: Vec<&mut UnifiedFluxModel> = ranks.iter_mut().collect();
            UnifiedFluxModel::forward_sequence_f32(
                &mut ranks, &clique, config, &latent, shape, &[0.637], &cond,
            )
        })?;
    }

    std::fs::remove_file(path)?;
    Ok(())
}
