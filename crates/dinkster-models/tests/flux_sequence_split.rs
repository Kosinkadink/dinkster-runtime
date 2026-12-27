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
use support::{difference, values, LATENT_CHANNELS, POOLED_DIM, TEXT_DIM};

/// Heads of the model: two ranks and three can each take whole heads.
const HEADS: usize = 6;

/// One prediction with the text and the image tokens divided among `ranks`.
fn divided(
    ranks: &mut [UnifiedFluxModel],
    config: Usp2dConfig,
    latent: &[f32],
    shape: DiffusionTensorShape,
    cond: &DiffusionConditioning,
) -> Result<Vec<f32>> {
    let mut ranks: Vec<&mut UnifiedFluxModel> = ranks.iter_mut().collect();
    let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
    let tokens = cond.s_txt + shape.h.div_ceil(2) * shape.w.div_ceil(2);
    let clique = support::clique(backends, config, tokens, HEADS)?;
    UnifiedFluxModel::forward_sequence_f32(&mut ranks, &clique, config, latent, shape, &[0.637], cond)
}

#[test]
fn a_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_flux("split", HEADS);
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
        ranks[0].backend().bind_thread();
        let whole = ranks[0].forward_raw_host_f32(&latent, shape, &[0.637], &cond, (0., 0.), None)?;
        assert!(whole.iter().all(|value| value.is_finite()));
        let mut run = |heads: usize, ring: usize, fp8: bool| {
            let config = Usp2dConfig::new(heads, ring, fp8)?;
            divided(&mut ranks[..heads * ring], config, &latent, shape, &cond)
        };
        let case = |heads: usize, ring: usize| {
            format!("{text} text tokens and a latent of {height} by {width} on {heads} by {ring} ranks")
        };

        // Ulysses gives each rank whole heads, exchanges BF16 and hands every head its
        // keys in the order one rank holds them, the padding last. Each pass here has
        // ranks that meet through memory of its own, so none may replay what an earlier
        // one recorded.
        for heads in [2, 3] {
            for pass in ["first", "second"] {
                assert_eq!(run(heads, 1, false)?, whole, "{}, {pass} pass", case(heads, 1));
            }
        }
        // Ring joins the parts of each sum in another order, and FP8 rounds what it
        // sends to three bits. One BF16 step at the largest value is 0.0044 of it: Ring
        // lands within 0.011 of one rank on an RTX 4070 Ti and FP8 within 0.032.
        for (heads, ring) in [(1, 2), (1, 3), (1, 4), (2, 2), (2, 1), (3, 1)] {
            let exact = run(heads, ring, false)?;
            assert!(difference(&exact, &whole) < 0.02, "{}", case(heads, ring));
            let packed = run(heads, ring, true)?;
            assert!(difference(&packed, &whole) < 0.05, "{} with FP8", case(heads, ring));
            assert_ne!(packed, exact, "FP8 transfers left the prediction as it was");
        }
    }

    // A linear layer rounds one row another way than it rounds several. Three text
    // tokens leave the second of two ranks one, so its text is within a step of one
    // rank's and no longer the same.
    let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, 10, 6);
    let latent = values(shape.c * shape.h * shape.w, 3);
    let config = Usp2dConfig::new(2, 1, false)?;
    let cond = prompt(3);
    ranks[0].backend().bind_thread();
    let whole = ranks[0].forward_raw_host_f32(&latent, shape, &[0.637], &cond, (0., 0.), None)?;
    let one_row = divided(&mut ranks[..2], config, &latent, shape, &cond)?;
    assert!(difference(&one_row, &whole) < 0.02, "a rank with one text token");

    // Every rank holds text and image tokens, so one text token is refused for two.
    let refused = divided(&mut ranks[..2], config, &latent, shape, &prompt(1)).unwrap_err();
    let words = format!("{refused:#}");
    assert!(words.contains("1 and 15 tokens leave one of 2 ranks without a token of both"), "{words}");

    std::fs::remove_file(path)?;
    Ok(())
}
