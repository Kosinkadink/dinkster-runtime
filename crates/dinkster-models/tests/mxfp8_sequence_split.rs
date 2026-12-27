//! A prediction of an MXFP8 checkpoint whose tokens are divided among ranks is the
//! prediction of one rank, whatever rows each rank holds.
//!
//! A GPU that multiplies MXFP8 natively does so for rows in whole thirty-twos and decodes
//! the weights for any other count, and the two products differ in most outputs. A rank
//! tells each layer the rows one device multiplies, so it multiplies its share the same
//! way. Ulysses exchanges BF16 and keeps the order of every sum, so the predictions are
//! the same to the bit. A GPU without the native product decodes everything.
//!
//! The ranks share one device, so this file is a process of its own with one test.

mod support;

use anyhow::Result;
use dinkster_models::flux::FluxEngine;
use dinkster_models::qwen_image::QwenImageEngine;
use dinkster_models::unified::{
    ConditioningBuffer, DiffusionConditioning, DiffusionModel, DiffusionTensorShape,
    UnifiedFluxModel, UnifiedQwenImageModel, UnifiedWanModel,
};
use dinkster_models::wan::WanEngine;
use dinkster_nn::Usp2dConfig;
use support::{values, HEADS, LATENT_CHANNELS, POOLED_DIM, SPLIT_HEADS, TEXT_DIM};

/// Text tokens and a latent's height and width, with patches of 2 by 2, and the ranks
/// that divide them.
///
/// 32 text tokens and 64 patches multiply natively on one rank, each stream and both
/// together. Two ranks hold 16 and 32 of them, 48 together, and three hold 11 or 10 and
/// 21 or 22: no whole thirty-two of text, and of the image only on two.
///
/// 63 text tokens and 65 patches are decoded on one rank, and the 128 together multiply
/// natively. The first of two ranks holds 32 of each.
const TEXT_AND_IMAGE: [(usize, usize, usize, &[usize]); 2] = [(32, 16, 16, &[2, 3]), (63, 10, 26, &[2])];

#[test]
fn an_mxfp8_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }

    let path = support::write_tiny_mxfp8_wan("split");
    {
        let rank = || -> Result<UnifiedWanModel> {
            let backend = support::rank_device()?;
            Ok(UnifiedWanModel::new(backend.clone(), WanEngine::load(&backend, &path)?))
        };
        let mut ranks = [rank()?, rank()?];
        let cond = DiffusionConditioning::new(values(7 * TEXT_DIM, 11), 1, 7, TEXT_DIM);
        let config = Usp2dConfig::new(HEADS, 1, false)?;
        // 96 tokens multiply natively on one rank and each of two holds 48. 63 are
        // decoded on one rank, and the two hold 32, one of them padding. With a timestep
        // for each of three frames the time embedding has a row for every token.
        let whole_frames: &[f32] = &[637.0, 412.0, 188.0];
        for (frames, height, width, timestep) in
            [(3, 8, 16, &[637.0][..]), (7, 6, 6, &[637.0][..]), (3, 8, 16, whole_frames)]
        {
            let shape = DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, frames, height, width);
            let latent = values(shape.c * shape.f * shape.h * shape.w, 3);
            ranks[0].backend().bind_thread();
            let whole = ranks[0].forward_raw_host_f32(&latent, shape, timestep, &cond, (0., 0.), None)?;
            assert!(whole.iter().all(|value| value.is_finite()));
            let mut ranks: Vec<&mut UnifiedWanModel> = ranks.iter_mut().collect();
            let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
            let tokens = ranks[0].engine.sequence_tokens(shape.f, shape.h, shape.w);
            let clique = support::clique(backends, config, tokens, HEADS)?;
            let split = UnifiedWanModel::forward_sequence_f32(
                &mut ranks, &clique, config, &latent, shape, timestep, &cond,
            )?;
            assert!(split == whole, "Wan, {tokens} tokens with {} timesteps", timestep.len());
        }
    }
    std::fs::remove_file(path)?;

    let path = support::write_tiny_mxfp8_flux("split", SPLIT_HEADS);
    {
        let rank = || -> Result<UnifiedFluxModel> {
            let backend = support::rank_device()?;
            Ok(UnifiedFluxModel::new(backend.clone(), FluxEngine::load(&backend, &path)?))
        };
        let mut ranks = [rank()?, rank()?, rank()?];
        for (text, height, width, counts) in TEXT_AND_IMAGE {
            let mut cond = DiffusionConditioning::new(values(text * TEXT_DIM, 11), 1, text, TEXT_DIM);
            cond.pooled_f32 = Some(ConditioningBuffer::shared(values(POOLED_DIM, 5)));
            cond.guidance = Some(3.5);
            let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, height, width);
            let latent = values(shape.c * shape.h * shape.w, 3);
            ranks[0].backend().bind_thread();
            let whole = ranks[0].forward_raw_host_f32(&latent, shape, &[0.637], &cond, (0., 0.), None)?;
            assert!(whole.iter().all(|value| value.is_finite()));
            for &count in counts {
                let config = Usp2dConfig::new(count, 1, false)?;
                let mut ranks: Vec<&mut UnifiedFluxModel> = ranks[..count].iter_mut().collect();
                let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
                let tokens = text + height / 2 * (width / 2);
                let clique = support::clique(backends, config, tokens, SPLIT_HEADS)?;
                let split = UnifiedFluxModel::forward_sequence_f32(
                    &mut ranks, &clique, config, &latent, shape, &[0.637], &cond,
                )?;
                assert!(split == whole, "Flux, {text} text tokens and {height} by {width} on {count} ranks");
            }
        }
    }
    std::fs::remove_file(path)?;

    let path = support::write_tiny_mxfp8_qwen_image("split", SPLIT_HEADS);
    {
        let rank = || -> Result<UnifiedQwenImageModel> {
            let backend = support::rank_device()?;
            Ok(UnifiedQwenImageModel::new(backend.clone(), QwenImageEngine::load(&backend, &path)?))
        };
        let mut ranks = [rank()?, rank()?, rank()?];
        for (text, height, width, counts) in TEXT_AND_IMAGE {
            let cond = DiffusionConditioning::new(values(text * TEXT_DIM, 11), 1, text, TEXT_DIM);
            let shape = DiffusionTensorShape::bchw(1, LATENT_CHANNELS, height, width);
            let latent = values(shape.c * shape.h * shape.w, 3);
            ranks[0].backend().bind_thread();
            let whole = ranks[0].forward_raw_host_f32(&latent, shape, &[0.637], &cond, (0., 0.), None)?;
            assert!(whole.iter().all(|value| value.is_finite()));
            for &count in counts {
                let config = Usp2dConfig::new(count, 1, false)?;
                let mut ranks: Vec<&mut UnifiedQwenImageModel> = ranks[..count].iter_mut().collect();
                let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
                let tokens = text + height / 2 * (width / 2);
                let clique = support::clique(backends, config, tokens, SPLIT_HEADS)?;
                let split = UnifiedQwenImageModel::forward_sequence_f32(
                    &mut ranks, &clique, config, &latent, shape, &[0.637], &cond,
                )?;
                assert!(
                    split == whole,
                    "Qwen-Image, {text} text tokens and {height} by {width} on {count} ranks"
                );
            }
        }
    }
    std::fs::remove_file(path)?;
    Ok(())
}
