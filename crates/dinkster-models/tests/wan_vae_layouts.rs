//! A Wan decode gives the same values whichever way its workspace let it run.

use anyhow::Result;
use dinkster_hal::CudaBackend;
use dinkster_models::wan_vae::WanVaeEngine;

const MIB: usize = 1 << 20;

/// A latent of `[frames, height, width]`, with values that differ from one element to the
/// next in every direction.
fn latent(channels: usize, [frames, height, width]: [usize; 3]) -> Vec<f32> {
    (0..channels * frames * height * width)
        .map(|at| ((at * 2_654_435_761) % 1999) as f32 / 999.5 - 1.0)
        .collect()
}

/// The decode of a latent of `shape` by the checkpoint at `path` on a device of `budget`
/// bytes.
fn decoded(path: &str, wan22: bool, shape: [usize; 3], budget: usize) -> Result<Vec<f32>> {
    let backend = CudaBackend::new(budget)?;
    let mut vae = WanVaeEngine::load(&backend, path)?;
    assert_eq!(vae.is_wan22(), wan22, "the checkpoint is of the other Wan autoencoder");
    let [frames, height, width] = shape;
    vae.decode_host_f32(&latent(vae.z_dim(), shape), 1, frames, height, width)
}

/// Decodes on devices of `most` MiB down to `least` in steps of 32 MiB, which takes the
/// decoder through every way it has for the latent, and returns the least budget that
/// decoded. Every decode gives the values of the first to the bit, and once a budget is too
/// little for the last way it and every smaller one are refused: no way gives other values.
fn least_budget_with_the_same_values(
    path: &str,
    wan22: bool,
    shape: [usize; 3],
    most: usize,
    least: usize,
) -> usize {
    let first = decoded(path, wan22, shape, most * MIB).unwrap();
    assert!(first.iter().all(|value| value.is_finite()));
    let mut reached = most;
    let mut refused = false;
    for budget in (least..most).rev().step_by(32) {
        match decoded(path, wan22, shape, budget * MIB) {
            Ok(values) => {
                assert!(!refused, "{budget} MiB decoded after a larger budget was refused");
                assert!(values == first, "the decode on {budget} MiB gave other values");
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

/// With room for every chunk whole a video decode runs them whole. With less it gives the
/// frames each temporal upsample makes to the later layers one at a time, and with less
/// again it keeps in host memory the frames its causal convolutions hold from chunk to
/// chunk, those of the smallest frames first. The budgets pass through all of them.
#[test]
#[ignore = "needs DINKSTER_WAN_VAE, the path of a Wan 2.2 autoencoder checkpoint"]
fn a_wan22_video_decodes_to_the_same_values_in_every_way() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN_VAE").expect("DINKSTER_WAN_VAE names the checkpoint");
    let least = least_budget_with_the_same_values(&path, true, [5, 32, 32], 4096, 1536);
    assert!(least <= 2816, "the decode needed {least} MiB");
}

/// A Wan 2.1 video decode has the same ways, over chunks of two latent frames.
#[test]
#[ignore = "needs DINKSTER_WAN21_VAE, the path of a Wan 2.1 autoencoder checkpoint"]
fn a_wan21_video_decodes_to_the_same_values_in_every_way() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN21_VAE").expect("DINKSTER_WAN21_VAE names the checkpoint");
    let least = least_budget_with_the_same_values(&path, false, [5, 32, 32], 2048, 512);
    assert!(least <= 1024, "the decode needed {least} MiB");
}

/// A Wan 2.1 image decode runs its layers after the middle block on all rows at once, and
/// with less room in bands of rows, each computed from the rows around it that its pixels
/// depend on.
#[test]
#[ignore = "needs DINKSTER_WAN21_VAE, the path of a Wan 2.1 autoencoder checkpoint"]
fn a_wan21_image_decodes_to_the_same_values_in_every_way() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN21_VAE").expect("DINKSTER_WAN21_VAE names the checkpoint");
    let least = least_budget_with_the_same_values(&path, false, [1, 160, 160], 2304, 1024);
    assert!(least <= 1728, "the decode needed {least} MiB");
}
