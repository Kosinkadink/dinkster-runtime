//! A Flux prediction whose text and rows are divided among ranks is the prediction of one
//! rank.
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
use support::{difference, values, HEADS, LATENT_CHANNELS, POOLED_DIM, TEXT_DIM};

/// One prediction with the text and the rows divided among `ranks`.
fn divided(
    ranks: &mut [UnifiedFluxModel],
    config: Usp2dConfig,
    latent: &[f32],
    shape: DiffusionTensorShape,
    cond: &DiffusionConditioning,
) -> Result<Vec<f32>> {
    let mut ranks: Vec<&mut UnifiedFluxModel> = ranks.iter_mut().collect();
    let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
    let tokens = cond.s_txt + shape.h / 2 * (shape.w / 2);
    let clique = support::clique(backends, config, tokens)?;
    UnifiedFluxModel::forward_sequence_f32(&mut ranks, &clique, config, latent, shape, &[0.637], cond)
}

#[test]
fn a_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_flux("split");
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
    // Twelve text tokens and twelve patch rows of three: both divide among two ranks,
    // three and four.
    let cond = prompt(12);
    let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, 24, 6);
    let latent = values(shape.c * shape.h * shape.w, 3);
    ranks[0].backend().bind_thread();
    let whole = ranks[0].forward_raw_host_f32(&latent, shape, &[0.637], &cond, (0., 0.), None)?;
    assert!(whole.iter().all(|value| value.is_finite()));
    let mut run = |heads: usize, ring: usize, fp8: bool| {
        let config = Usp2dConfig::new(heads, ring, fp8)?;
        divided(&mut ranks[..heads * ring], config, &latent, shape, &cond)
    };

    // Ulysses gives each rank whole heads, exchanges BF16 and hands every head its keys
    // in the order one rank holds them. Each pass here has ranks that meet through memory
    // of its own, so none may replay what an earlier one recorded.
    for pass in ["first", "second"] {
        assert_eq!(run(HEADS, 1, false)?, whole, "The {pass} Ulysses pass changed the prediction");
    }
    // Ring joins the parts of each sum in another order, and FP8 rounds what it sends.
    // One BF16 step at the largest value is 0.0044 of it: Ring lands within two steps of
    // one rank on an RTX 4070 Ti and FP8 within three.
    for (heads, ring) in [(1, 2), (1, 3), (HEADS, 2), (HEADS, 1)] {
        let exact = run(heads, ring, false)?;
        assert!(difference(&exact, &whole) < 0.02, "{heads} by {ring} ranks");
        let packed = run(heads, ring, true)?;
        assert!(difference(&packed, &whole) < 0.03, "{heads} by {ring} ranks with FP8");
        assert_ne!(packed, exact, "FP8 transfers left the prediction as it was");
    }

    // Every rank holds as much text as the others, so seven tokens are refused for two.
    let config = Usp2dConfig::new(2, 1, false)?;
    let refused = divided(&mut ranks[..2], config, &latent, shape, &prompt(7)).unwrap_err();
    assert!(refused.to_string().contains("7 text tokens to divide among 2 ranks"), "{refused:#}");

    std::fs::remove_file(path)?;
    Ok(())
}
