//! A Qwen-Image prediction whose text and image tokens are divided among ranks is the
//! prediction of one rank, whether or not they divide evenly.
//!
//! The ranks share one device, so this file is a process of its own with one test.

mod support;

use anyhow::Result;
use dinkster_models::qwen_image::QwenImageEngine;
use dinkster_models::unified::{DiffusionConditioning, DiffusionModel, UnifiedQwenImageModel};
use support::{values, SPLIT_HEADS, TEXT_DIM};

#[test]
fn a_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_qwen_image("split", SPLIT_HEADS);
    let rank = || -> Result<UnifiedQwenImageModel> {
        let backend = support::rank_device()?;
        Ok(UnifiedQwenImageModel::new(backend.clone(), QwenImageEngine::load(&backend, &path)?))
    };
    let mut ranks = [rank()?, rank()?, rank()?, rank()?];
    let prompt = |text_tokens: usize| {
        DiffusionConditioning::new(values(text_tokens * TEXT_DIM, 11), 1, text_tokens, TEXT_DIM)
    };
    support::uneven_shares_match_one_rank(2, prompt, |config, latent, shape, cond| {
        let Some(config) = config else {
            ranks[0].backend().bind_thread();
            return ranks[0].forward_raw_host_f32(latent, shape, &[0.637], cond, (0., 0.), None);
        };
        let mut ranks: Vec<&mut UnifiedQwenImageModel> =
            ranks[..config.world_size()].iter_mut().collect();
        let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
        let tokens = cond.s_txt + shape.h.div_ceil(2) * shape.w.div_ceil(2);
        let clique = support::clique(backends, config, tokens, SPLIT_HEADS)?;
        UnifiedQwenImageModel::forward_sequence_f32(
            &mut ranks, &clique, config, latent, shape, &[0.637], cond,
        )
    })?;

    std::fs::remove_file(path)?;
    Ok(())
}
