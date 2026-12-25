//! A Wan 2.2 video decodes to the same values whichever way its workspace let it run.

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
fn decoded(path: &str, budget: usize) -> Result<Vec<f32>> {
    let backend = CudaBackend::new(budget)?;
    let mut vae = WanVaeEngine::load(&backend, path)?;
    assert!(
        vae.is_wan22(),
        "DINKSTER_WAN_VAE names a Wan 2.2 autoencoder"
    );
    vae.decode_host_f32(&latent(vae.z_dim()), 1, 5, 20, 36)
}

/// With room for every chunk whole the decoder runs them whole. With less it gives the
/// frames each temporal upsample makes to the later stages one at a time, which needs
/// about 500 MiB less for this latent, and the video is the same to the bit. With too
/// little for that it is refused: there is no third way that gives other values.
#[test]
#[ignore = "needs DINKSTER_WAN_VAE, the path of a Wan 2.2 autoencoder checkpoint"]
fn a_wan22_video_decodes_to_the_same_values_whole_and_frame_by_frame() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_WAN_VAE").expect("DINKSTER_WAN_VAE names the checkpoint");
    let whole = decoded(&path, 8192 * MIB).unwrap();
    assert!(whole.iter().all(|value| value.is_finite()));
    // The checkpoint is 1346 MiB on the device, and the device's context and libraries
    // count for 290 MiB. The decode of whole chunks needs 1510 MiB beside them; frame by
    // frame it needs 994 MiB.
    let by_frame = decoded(&path, 2816 * MIB).unwrap();
    assert!(whole == by_frame, "the decode frame by frame gave other values");
    let refused = decoded(&path, 2048 * MIB).unwrap_err();
    assert!(format!("{refused:#}").contains("refused"), "{refused:#}");
}
