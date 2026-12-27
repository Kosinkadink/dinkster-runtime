//! A Wan prediction whose tokens are divided among ranks is the prediction of one rank.
//!
//! The ranks share one device, so this file is a process of its own with one test.

mod support;

use anyhow::Result;
use dinkster_kernels::{AttentionPrecisionPolicy, AttentionSchedule, AttentionStepContext};
use dinkster_models::unified::{
    DiffusionConditioning, DiffusionModel, DiffusionTensorShape, UnifiedWanModel,
};
use dinkster_models::wan::WanEngine;
use dinkster_nn::Usp2dConfig;
use support::{difference, values, HEADS, LATENT_CHANNELS, TEXT_DIM};

/// One prediction with the tokens divided among `ranks`.
fn divided(
    ranks: &mut [UnifiedWanModel],
    config: Usp2dConfig,
    latent: &[f32],
    shape: DiffusionTensorShape,
    timestep: &[f32],
    cond: &DiffusionConditioning,
) -> Result<Vec<f32>> {
    let mut ranks: Vec<&mut UnifiedWanModel> = ranks.iter_mut().collect();
    let backends = ranks.iter().map(|rank| rank.backend().clone()).collect();
    let tokens = ranks[0].engine.sequence_tokens(shape.f, shape.h, shape.w);
    let clique = support::clique(backends, config, tokens, HEADS)?;
    UnifiedWanModel::forward_sequence_f32(&mut ranks, &clique, config, latent, shape, timestep, cond)
}

#[test]
fn a_prediction_divided_among_ranks_is_the_prediction_of_one() -> Result<()> {
    if !support::ranks_can_share_a_device()? {
        return Ok(());
    }
    let path = support::write_tiny_wan("split", &[]);
    let rank = || -> Result<UnifiedWanModel> {
        let backend = support::rank_device()?;
        Ok(UnifiedWanModel::new(backend.clone(), WanEngine::load(&backend, &path)?))
    };
    let mut ranks = [rank()?, rank()?, rank()?, rank()?];
    let text_tokens = 7;
    let cond =
        DiffusionConditioning::new(values(text_tokens * TEXT_DIM, 11), 1, text_tokens, TEXT_DIM);
    let timestep = [637.0];

    // 45 and 20 tokens: neither divides among the ranks that run it below, so the last
    // rank of each split runs padding beside its tokens.
    let shapes = [
        DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, 3, 6, 10),
        DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, 2, 4, 10),
    ];
    let latent = |shape: DiffusionTensorShape| values(shape.c * shape.f * shape.h * shape.w, 3);
    let mut whole = Vec::new();
    for shape in shapes {
        ranks[0].backend().bind_thread();
        let out =
            ranks[0].forward_raw_host_f32(&latent(shape), shape, &timestep, &cond, (0., 0.), None)?;
        assert!(out.iter().all(|value| value.is_finite()));
        whole.push(out);
    }

    let run = |ranks: &mut [UnifiedWanModel], config, shape| {
        divided(ranks, config, &latent(shape), shape, &timestep, &cond)
    };
    // Ulysses gives each rank whole heads and exchanges BF16: every head attends over
    // the same keys in the same order as on one rank.
    let ulysses = run(&mut ranks[..2], Usp2dConfig::new(2, 1, false)?, shapes[0])?;
    assert_eq!(ulysses, whole[0], "Ulysses changed the prediction");
    // Ring joins the parts of each sum in another order, and FP8 rounds what it sends.
    // One BF16 step at the largest value is 0.0044 of it: Ring lands within two steps of
    // one rank on an RTX 4070 Ti and FP8 within three. Four ranks hold twelve tokens of
    // the first latent each, three of the last rank's padding.
    for (heads, ring, at) in [(1, 2, 0), (1, 3, 1), (HEADS, 2, 0), (HEADS, 1, 0)] {
        let (count, shape, expected) = (heads * ring, shapes[at], &whole[at]);
        let exact = run(&mut ranks[..count], Usp2dConfig::new(heads, ring, false)?, shape)?;
        assert!(difference(&exact, expected) < 0.02, "{heads} by {ring} ranks");
        let packed = run(&mut ranks[..count], Usp2dConfig::new(heads, ring, true)?, shape)?;
        assert!(difference(&packed, expected) < 0.03, "{heads} by {ring} ranks with FP8");
        assert_ne!(packed, exact, "FP8 transfers left the prediction as it was");
        // Ring alone passes the same keys and values through host memory when asked.
        if heads == 1 {
            let hosted = Usp2dConfig::new(1, ring, false)?.through_host_memory()?;
            let hosted = run(&mut ranks[..count], hosted, shape)?;
            assert_eq!(hosted, exact, "{ring} ranks through host memory");
        }
    }

    // Each frame has a timestep of its own, and a rank reads those of its own tokens.
    let frames = [637.0, 412.0, 188.0];
    let input = latent(shapes[0]);
    ranks[0].backend().bind_thread();
    let whole_frames =
        ranks[0].forward_raw_host_f32(&input, shapes[0], &frames, &cond, (0., 0.), None)?;
    assert_ne!(whole_frames, whole[0]);
    let config = Usp2dConfig::new(2, 1, false)?;
    let split_frames = divided(&mut ranks[..2], config, &input, shapes[0], &frames, &cond)?;
    assert_eq!(split_frames, whole_frames, "A rank read another rank's timesteps");

    // The planner refuses a count that does not divide the heads, and so do the ranks.
    let config = Usp2dConfig::new(3, 1, false)?;
    let refused = run(&mut ranks[..3], config, shapes[0]).unwrap_err();
    assert!(refused.to_string().contains("2 attention heads do not divide among 3 ranks"));
    // Five tokens leave the fourth rank none.
    let short = DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, 1, 2, 10);
    let refused = run(&mut ranks, Usp2dConfig::new(1, 4, false)?, short).unwrap_err();
    assert!(refused.to_string().contains("5 tokens leave one of 4 ranks without a token"));

    // A rank that cannot run its part ends the pass for all of them with its own reason,
    // and the same ranks run the next pass.
    ranks[1].engine.set_pv_skip_eps(Some(0.01))?;
    let refused = run(&mut ranks[..2], Usp2dConfig::new(1, 2, false)?, shapes[0]).unwrap_err();
    assert!(refused.to_string().contains("does not support PV-skip attention"), "{refused:#}");
    ranks[1].engine.set_pv_skip_eps(None)?;
    let again = run(&mut ranks[..2], Usp2dConfig::new(2, 1, false)?, shapes[0])?;
    assert_eq!(again, whole[0]);

    // Under an attention schedule the exchange runs kernels of its own for
    // self-attention and reports the scheduled method as replaced in every block. A
    // rank's attention over the text runs outside the exchange and keeps the schedule.
    let schedule = std::sync::Arc::new(AttentionSchedule::parse(r#"{"dense": "sage2++"}"#)?);
    let scheduled = {
        let mut context = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 1, 4);
        context.schedule = Some(schedule.clone());
        let _installed = context.install();
        run(&mut ranks[..2], Usp2dConfig::new(2, 1, false)?, shapes[0])?
    };
    let rows: Vec<serde_json::Value> = serde_json::from_str(&schedule.report()?)?;
    for block in 0..3 {
        let at = |site: &str, field: &str| -> Vec<Option<&str>> {
            let here = rows.iter().filter(|row| row["block"] == block && row["site"] == site);
            here.map(|row| row[field].as_str()).collect()
        };
        assert_eq!(at("self", "actual"), [Some("ulysses")], "block {block}: {rows:?}");
        let text = at("text_cross", "requested");
        assert!(!text.is_empty() && text.iter().all(|&asked| asked == Some("sage_int8_fp8")), "{rows:?}");
    }
    // The method rounds the text attention where a device runs it, and nothing else.
    assert!(difference(&scheduled, &whole[0]) < 0.02, "a split under a schedule");

    // INT8 attention is a method the exchange runs itself: a head split runs it over
    // whole heads, as one rank does, and Ring over part of the keys at a time. 150
    // tokens are enough for it; the seven of the text are not, on one rank or many.
    let long = DiffusionTensorShape::bcfhw(1, LATENT_CHANNELS, 3, 10, 20);
    ranks[0].backend().bind_thread();
    let exact =
        ranks[0].forward_raw_host_f32(&latent(long), long, &timestep, &cond, (0., 0.), None)?;
    let schedule = |required: bool| {
        let schedule = format!(r#"{{"dense": "ck_int8", "require": {required}}}"#);
        AttentionSchedule::parse(&schedule).map(std::sync::Arc::new)
    };
    let mut under = |schedule: &std::sync::Arc<AttentionSchedule>, config: Option<Usp2dConfig>| {
        let mut context = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 1, 4);
        context.schedule = Some(schedule.clone());
        let _installed = context.install();
        let input = latent(long);
        match config {
            Some(config) => run(&mut ranks[..config.world_size()], config, long),
            None => {
                ranks[0].backend().bind_thread();
                ranks[0].forward_raw_host_f32(&input, long, &timestep, &cond, (0., 0.), None)
            }
        }
    };
    // What ran for each block's attention over the video, and the kernel inside a split.
    let ran = |schedule: &AttentionSchedule| -> Result<Vec<_>> {
        let rows: Vec<serde_json::Value> = serde_json::from_str(&schedule.report()?)?;
        Ok(rows
            .iter()
            .filter(|row| row["site"] == "self")
            .map(|row| [&row["actual"], &row["kernel"]].map(|field| field.as_str().map(str::to_owned)))
            .collect())
    };
    let named = |actual: &str, kernel: Option<&str>| {
        vec![[Some(actual.to_owned()), kernel.map(str::to_owned)]; 3]
    };
    let preferred = schedule(false)?;
    let int8 = under(&preferred, None)?;
    assert_eq!(ran(&preferred)?, named("ck_int8", None));
    assert_ne!(int8, exact, "INT8 attention left the prediction as it was");
    let preferred = schedule(false)?;
    let heads = under(&preferred, Some(Usp2dConfig::new(2, 1, false)?))?;
    assert_eq!(ran(&preferred)?, named("ulysses", Some("ck_int8")));
    assert_eq!(heads, int8, "INT8 attention over whole heads");
    let preferred = schedule(false)?;
    let ring = under(&preferred, Some(Usp2dConfig::new(1, 2, false)?))?;
    assert_eq!(ran(&preferred)?, named("ring", Some("ck_int8")));
    assert_ne!(ring, int8);
    assert!(difference(&ring, &int8) < 0.03, "INT8 attention in Ring: {}", difference(&ring, &int8));
    // Required INT8 cannot run for the text. One rank learns it at the text of the first
    // block, after that block's attention over the video. A split settles every block
    // and rank before one starts, so it refuses with nothing run and nothing reported.
    let required = schedule(true)?;
    let refused = under(&required, None).unwrap_err().to_string();
    assert!(refused.contains("Required ck_int8 unavailable"), "{refused}");
    assert_eq!(ran(&required)?.len(), 1);
    for config in [Usp2dConfig::new(1, 2, false)?, Usp2dConfig::new(2, 1, false)?] {
        let required = schedule(true)?;
        let refused = under(&required, Some(config)).unwrap_err().to_string();
        assert!(refused.contains("Required ck_int8 unavailable in"), "{refused}");
        assert!(refused.contains("for the TextCross attention of rank 0"), "{refused}");
        assert_eq!(required.report()?, "[]");
    }

    // Ranks that were parked take their scratch from weights that fill their devices.
    let config = Usp2dConfig::new(1, 2, false)?;
    let backends = ranks[..2].iter().map(|rank| rank.backend().clone()).collect();
    let clique = support::clique(backends, config, 45, HEADS)?;
    let input = latent(shapes[0]);
    support::a_split_takes_its_scratch_from_weights(&mut ranks[..2], |ranks| {
        let mut ranks: Vec<&mut UnifiedWanModel> = ranks.iter_mut().collect();
        UnifiedWanModel::forward_sequence_f32(
            &mut ranks, &clique, config, &input, shapes[0], &timestep, &cond,
        )
    })?;

    std::fs::remove_file(path)?;
    Ok(())
}
