//! A Wan video decodes to the same values whichever way its workspace let it run.

use anyhow::Result;
use dinkster_hal::CudaBackend;
use dinkster_models::wan_vae::WanVaeEngine;

const MIB: usize = 1 << 20;

/// A latent of five frames of 20 by 36, with values that differ from one element to the
/// next in every direction.
fn latent(channels: usize) -> Vec<f32> {
    (0..channels * 5 * 20 * 36)
        .map(|at| ((at * 2_654_435_761) % 1999) as f32 / 999.5 - 1.0)
        .collect()
}

/// The decode of `latent` by the checkpoint at `path` on a device of `budget` bytes.
fn decoded(path: &str, wan22: bool, budget: usize) -> Result<Vec<f32>> {
    let backend = CudaBackend::new(budget)?;
    let mut vae = WanVaeEngine::load(&backend, path)?;
    assert_eq!(vae.is_wan22(), wan22, "the checkpoint is of the other Wan autoencoder");
    vae.decode_host_f32(&latent(vae.z_dim()), 1, 5, 20, 36)
}

/// Decodes on devices of `most` MiB down to `least` in steps of 32 MiB, which takes the
/// decoder through every way it has, and returns the least budget that decoded. Every
/// decode gives the values of the first to the bit, and once a budget is too little for
/// the last way it and every smaller one are refused: no way gives other values.
fn least_budget_with_the_same_video(path: &str, wan22: bool, most: usize, least: usize) -> usize {
    let first = decoded(path, wan22, most * MIB).unwrap();
    assert!(first.iter().all(|value| value.is_finite()));
    let mut reached = most;
    let mut refused = false;
    for budget in (least..most).rev().step_by(32) {
        match decoded(path, wan22, budget * MIB) {
            Ok(video) => {
                assert!(!refused, "{budget} MiB decoded after a larger budget was refused");
                assert!(video == first, "the decode on {budget} MiB gave other values");
                reached = budget;
            }
            Err(error) => {
                assert!(format!("{error:#}").contains("refused"), "{error:#}");
                refused = true;
            }
        }
    }
    reached
}

/// With room for every chunk whole a Wan 2.2 decode runs them whole. With less it gives
/// the frames each temporal upsample makes to the later stages one at a time, and with
/// less again it keeps in host memory the frames its causal convolutions hold from chunk
/// to chunk, those of the smallest frames first. The budgets pass through all of them.
#[test]
#[ignore = "needs DINKSTER_WAN_VAE, the path of a Wan 2.2 autoencoder checkpoint"]
fn a_wan22_video_decodes_to_the_same_values_in_every_way() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN_VAE").expect("DINKSTER_WAN_VAE names the checkpoint");
    let least = least_budget_with_the_same_video(&path, true, 3072, 1536);
    assert!(least <= 2048, "the decode needed {least} MiB");
}

/// A Wan 2.1 decode has one way to run its chunks, and with less device memory keeps in
/// host memory the frames its causal convolutions hold from chunk to chunk.
#[test]
#[ignore = "needs DINKSTER_WAN21_VAE, the path of a Wan 2.1 autoencoder checkpoint"]
fn a_wan21_video_decodes_to_the_same_values_in_every_way() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN21_VAE").expect("DINKSTER_WAN21_VAE names the checkpoint");
    let least = least_budget_with_the_same_video(&path, false, 2048, 512);
    assert!(least <= 1024, "the decode needed {least} MiB");
}
