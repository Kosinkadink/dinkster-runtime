//! A checkpoint small enough to load anywhere, for tests that have to run a real model
//! through the exports of the C ABI.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub mod ungranted;

/// Channels of every layer of the tiny decoder: the fewest its group norms divide.
const WIDTH: usize = 32;
/// Latent channels of the tiny decoder.
pub const TINY_VAE_LATENT_CHANNELS: usize = 4;

/// Writes an AutoencoderKL decoder of about 60,000 weights to a new file in the system's
/// temporary directory and returns its path. `dk_vae_engine_create` and
/// `dk_managed_vae_engine_create` load it as they load a Flux VAE, on the CPU device too,
/// and it decodes a `[n, 4, h, w]` latent to `[n, 3, h, w]` pixels: one resolution, the
/// middle blocks with their attention, and one block on the way up. `name` keeps the
/// files of tests that run beside each other apart.
pub fn write_tiny_autoencoder_kl(name: &str) -> PathBuf {
    let mut tensors: Vec<(String, Vec<usize>)> = Vec::new();
    let conv = |tensors: &mut Vec<_>, name: &str, out: usize, input: usize, k: usize| {
        tensors.push((format!("{name}.weight"), vec![out, input, k, k]));
        tensors.push((format!("{name}.bias"), vec![out]));
    };
    let norm = |tensors: &mut Vec<_>, name: &str| {
        tensors.push((format!("{name}.weight"), vec![WIDTH]));
        tensors.push((format!("{name}.bias"), vec![WIDTH]));
    };
    conv(
        &mut tensors,
        "decoder.conv_in",
        WIDTH,
        TINY_VAE_LATENT_CHANNELS,
        3,
    );
    for block in [
        "decoder.mid.block_1",
        "decoder.mid.block_2",
        "decoder.up.0.block.0",
    ] {
        norm(&mut tensors, &format!("{block}.norm1"));
        conv(&mut tensors, &format!("{block}.conv1"), WIDTH, WIDTH, 3);
        norm(&mut tensors, &format!("{block}.norm2"));
        conv(&mut tensors, &format!("{block}.conv2"), WIDTH, WIDTH, 3);
    }
    norm(&mut tensors, "decoder.mid.attn_1.norm");
    for part in ["q", "k", "v", "proj_out"] {
        conv(
            &mut tensors,
            &format!("decoder.mid.attn_1.{part}"),
            WIDTH,
            WIDTH,
            1,
        );
    }
    norm(&mut tensors, "decoder.norm_out");
    conv(&mut tensors, "decoder.conv_out", 3, WIDTH, 3);

    // Small values that differ from weight to weight, so the decoder computes something
    // and two decodes of one latent can be compared. Norm scales stay near one.
    let mut header = String::from("{");
    let mut data = Vec::new();
    let mut state = 0x2374_u32;
    for (name, shape) in &tensors {
        let start = data.len();
        let scale = name.contains("norm") && name.ends_with(".weight");
        for _ in 0..shape.iter().product::<usize>() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let value = if scale {
                1.0 + noise * 0.1
            } else {
                noise * 0.2
            };
            data.extend_from_slice(&value.to_le_bytes());
        }
        let shape = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        write!(
            header,
            r#""{name}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{start},{}]}},"#,
            data.len()
        )
        .unwrap();
    }
    header.pop();
    header.push('}');
    // The data starts at a multiple of eight bytes, as writers of the format leave it.
    while (8 + header.len()) % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    let path = std::env::temp_dir().join(format!(
        "dinkster-tiny-vae-{}-{name}.safetensors",
        std::process::id()
    ));
    std::fs::write(&path, file).unwrap();
    path
}

/// A latent the tiny decoder takes, `[1, 4, side, side]`, with values that differ.
pub fn tiny_latent(side: usize) -> Vec<f32> {
    (0..TINY_VAE_LATENT_CHANNELS * side * side)
        .map(|i| (i % 17) as f32 / 17.0 - 0.5)
        .collect()
}

/// Removes a file `write_tiny_autoencoder_kl` wrote.
pub fn remove(path: &Path) {
    let _ = std::fs::remove_file(path);
}
