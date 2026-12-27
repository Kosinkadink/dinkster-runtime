//! A Wan prediction for an image-to-video sample whose tokens are divided among ranks is
//! the prediction of one rank for that image.
//!
//! The ranks share one device, so this file is a process of its own with one test.

mod support;

use anyhow::Result;
use dinkster_models::unified::{
    ConditioningBuffer, ControlSlotSpec, DiffusionConditioning, DiffusionModel,
    DiffusionTensorShape, UnifiedWanModel,
};
use dinkster_models::wan::WanEngine;
use dinkster_nn::Usp2dConfig;
use support::{difference, values, LATENT_CHANNELS, TEXT_DIM};

#[test]
fn a_split_prediction_reads_the_image_one_rank_reads() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_image_wan("image-split");
    let rank = || -> Result<UnifiedWanModel> {
        let backend = support::rank_device()?;
        Ok(UnifiedWanModel::new(backend.clone(), WanEngine::load(&backend, &path)?))
    };
    let mut ranks = [rank()?, rank()?, rank()?];
    let cond = DiffusionConditioning::new(values(7 * TEXT_DIM, 11), 1, 7, TEXT_DIM);
    // 45 tokens, so the last rank of two or three runs padding beside its tokens.
    let shape = DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, 3, 6, 10);
    let latent = values(shape.c * shape.f * shape.h * shape.w, 3);
    let timestep = [637.0];

    // The first frame of the video is an image: its latent and a mask join the channels
    // every token reads.
    let image = |seed: usize| ControlSlotSpec {
        hint_f32: Some(ConditioningBuffer::shared(values(latent.len(), seed))),
        hint_shape: vec![1, shape.c, shape.f, shape.h, shape.w],
        start_pixel_frames: 1,
        ..Default::default()
    };
    let mut predictions = Vec::new();
    for seed in [5, 6] {
        assert!(ranks[0].sequence_split_takes(&image(seed)));
        for rank in &mut ranks {
            rank.backend().bind_thread();
            rank.attach_control_slots(vec![image(seed)])?;
        }
        ranks[0].backend().bind_thread();
        let whole = ranks[0].forward_raw_host_f32(&latent, shape, &timestep, &cond, (0., 0.), None)?;
        assert!(whole.iter().all(|value| value.is_finite()));

        let mut divided = |count: usize, config: Usp2dConfig| {
            let mut ranks: Vec<&mut UnifiedWanModel> = ranks[..count].iter_mut().collect();
            let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
            let tokens = ranks[0].engine.sequence_tokens(shape.f, shape.h, shape.w);
            let clique = support::clique(backends, config, tokens, support::HEADS)?;
            UnifiedWanModel::forward_sequence_f32(&mut ranks, &clique, config, &latent, shape, &timestep, &cond)
        };
        let ulysses = divided(2, Usp2dConfig::new(2, 1, false)?)?;
        assert_eq!(ulysses, whole, "Ulysses changed the prediction for image {seed}");
        let ring = divided(3, Usp2dConfig::new(1, 3, false)?)?;
        assert!(difference(&ring, &whole) < 0.02, "Ring over three ranks for image {seed}");
        predictions.push(whole);
    }
    assert_ne!(predictions[0], predictions[1], "The image changed nothing");

    // Any other control still stops a split, in planning and in the ranks.
    let audio = ControlSlotSpec { kind_override: Some("wan_s2v".into()), ..Default::default() };
    assert!(!ranks[0].sequence_split_takes(&audio));
    for rank in &mut ranks[..2] {
        rank.backend().bind_thread();
        rank.attach_control_slots(vec![image(5), audio.clone()])?;
    }
    let mut pair: Vec<&mut UnifiedWanModel> = ranks[..2].iter_mut().collect();
    let config = Usp2dConfig::new(2, 1, false)?;
    let backends = pair.iter().map(|rank| rank.backend().clone()).collect();
    let clique = support::clique(backends, config, 45, support::HEADS)?;
    let refused =
        UnifiedWanModel::forward_sequence_f32(&mut pair, &clique, config, &latent, shape, &timestep, &cond)
            .unwrap_err();
    assert!(refused.to_string().contains("does not support the control wan_s2v"), "{refused:#}");

    std::fs::remove_file(path)?;
    Ok(())
}
