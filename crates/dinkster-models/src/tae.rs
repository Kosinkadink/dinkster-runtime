//! Sub-Millisecond Tiny AutoEncoder (`TAE*`) Engine (`TAESD`, `TAESDXL`, `TAESD3`, `TAEF1`,
//! `TAEF2`, `FLUX.2-Tiny-AutoEncoder`, `TAEQI2_1`, `TAEHV`, `TAEW2_1`, `lighttaew2_2`,
//! `lighttaehy1_5`, and `TAELTX`).
//!
//! Executes entirely on GPU Tensor-Core NHWC `BF16` (`exec_conv2d_nhwc_bf16` + `GroupNorm`),
//! vectorizing video `TAEHV`/`TAEW2_1`/`TAELTX` `MemBlock`s across all `T` frames in parallel
//! (`cat([x_t, x_{t-1}], dim=C)` as a single `(N * T)` 2D batch!).

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, pack_conv2d_nhwc_bf16, Conv2dNhwcSpec, GroupNormSpec,
    IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_concat_last_dim_bf16, dk_groupnorm_silu_nhwc_bf16, dk_nchw_to_nhwc_bf16,
    dk_nhwc_bf16_to_nchw, dk_relu_bf16, dk_scale_bf16, dk_scaled_add_bf16, dk_silu_bf16,
    dk_upsample2x_nearest_nhwc_bf16,
};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::{BlobBuilder, BlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

fn upload_blob_vmm(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    builder: BlobBuilder,
) -> Result<VmmAllocation> {
    let blob_vec = builder.finish_vec();
    let weights_vmm = VmmAllocation::alloc(backend, blob_vec.len().max(256))?;
    if !blob_vec.is_empty() {
        let chunk_cap = blob_vec.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            dinkster_nn::par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &blob_vec[off..off + take],
            );
            weights_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    if backend.memory_telemetry().is_integrated {
        let _ = st.evict_os_page_cache();
    }
    Ok(weights_vmm)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaeVariantKind {
    /// HuggingFace `fal/FLUX.2-Tiny-AutoEncoder` (`128ch`, `16x`, `SiLU`, `extra_decoder` + `residual_decoder`).
    FalFlux2Tiny,
    /// ComfyUI 2D `TAESD` / `TAESDXL` / `TAESD3` / `TAEF1` / `TAEF2` / `TAEQI2_1` (`ReLU`).
    ComfyTaesd2d,
    /// Video 3D `TAEHV` / `TAEW2_1` / `lighttaew2_2` / `lighttaehy1_5` / `TAELTX` (`MemBlock` + `TGrow`/`TPool`).
    VideoTaehv3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaeAct {
    Relu,
    Silu,
    LeakyRelu02,
}

#[derive(Debug, Clone)]
struct TaeTinyBlockSpec {
    pool_in: Option<Conv2dNhwcSpec>,
    pool_gn: Option<GroupNormSpec>,
    pool_out: Option<Conv2dNhwcSpec>,
    conv0: Conv2dNhwcSpec,
    conv2: Conv2dNhwcSpec,
    conv4: Conv2dNhwcSpec,
    skip: Option<Conv2dNhwcSpec>,
    act: TaeAct,
}

#[derive(Debug, Clone)]
struct FalFlux2ExtraSpec {
    extra_encoder: Option<Conv2dNhwcSpec>,
    res_enc_conv0: Option<Conv2dNhwcSpec>,
    res_enc_gn: Option<GroupNormSpec>,
    res_enc_conv3: Option<Conv2dNhwcSpec>,
    /// Repacked `ConvTranspose2d(128 -> 32, k=4, s=2, p=1)` into equivalent `Conv2d(128 -> 128, k=3, s=1, p=1)` + `PixelShuffle(2)`.
    extra_decoder_ps2: Conv2dNhwcSpec,
    res_dec_conv0: Conv2dNhwcSpec,
    res_dec_gn: GroupNormSpec,
    res_dec_conv3: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct Tae2dDecoderStage {
    blocks: Vec<TaeTinyBlockSpec>,
    upsample_conv: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct Tae2dDecoderSpec {
    z_raw_channels: usize,
    out_channels: usize,
    patch_size: usize,
    clamp_before_conv_in: bool,
    act: TaeAct,
    conv_in: Conv2dNhwcSpec,
    stages: Vec<Tae2dDecoderStage>,
    final_block: TaeTinyBlockSpec,
    conv_out: Conv2dNhwcSpec,
    fal_extra: Option<FalFlux2ExtraSpec>,
}

#[derive(Debug, Clone)]
struct Tae2dEncoderStage {
    downsample_conv: Option<Conv2dNhwcSpec>,
    blocks: Vec<TaeTinyBlockSpec>,
}

#[derive(Debug, Clone)]
struct Tae2dEncoderSpec {
    in_channels: usize,
    z_raw_channels: usize,
    patch_size: usize,
    act: TaeAct,
    conv_in: Conv2dNhwcSpec,
    first_block: TaeTinyBlockSpec,
    stages: Vec<Tae2dEncoderStage>,
    conv_out: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct TaehvMemBlockSpec {
    c_in: usize,
    c_out: usize,
    conv0: Conv2dNhwcSpec, // [c_out, 2*c_in, 3, 3]
    conv2: Conv2dNhwcSpec,
    conv4: Conv2dNhwcSpec,
    skip: Option<Conv2dNhwcSpec>,
    act: TaeAct,
}

#[derive(Debug, Clone)]
struct TaehvUpStage {
    mem_blocks: Vec<TaehvMemBlockSpec>,
    tgrow_conv: Conv2dNhwcSpec, // [t_factor * c, c, 1, 1]
    t_factor: usize,
    spatial_conv: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct TaehvDecoderSpec {
    z_channels: usize,
    patch_size: usize,
    act: TaeAct,
    output_is_pm1: bool,
    t_upscale_total: usize,
    conv_in: Conv2dNhwcSpec,
    stages: Vec<TaehvUpStage>,
    tail_mem_blocks: Vec<TaehvMemBlockSpec>,
    conv_out: Conv2dNhwcSpec,
}

fn pack_gn_spec(
    st: &SafetensorsFile,
    prefix: &str,
    num_groups: usize,
    eps: f32,
    builder: &mut impl BlobSink,
) -> Result<GroupNormSpec> {
    let w = st.read_f32_vec(&format!("{prefix}.weight"))?;
    let b = st.read_f32_vec(&format!("{prefix}.bias"))?;
    let channels = w.len();
    let w_f32_off = builder.push_pod(&w);
    let b_f32_off = builder.push_pod(&b);
    Ok(GroupNormSpec {
        channels,
        num_groups,
        eps,
        w_f32_off,
        b_f32_off,
    })
}

/// Exact algebraic repack of PyTorch `ConvTranspose2d(c_in, c_out, k=4, stride=2, pad=1)`
/// (`weight: [c_in, c_out, 4, 4]`) into `Conv2d(c_in -> c_out * 4, k=3, stride=1, pad=1)`
/// followed by `PixelShuffle(2)` (`[c_out, 2, 2]`).
pub fn pack_conv_transpose2d_k4s2p1_as_ps2_conv3x3_nhwc_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv2dNhwcSpec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() != 4 || meta.shape[2] != 4 || meta.shape[3] != 4 {
        bail!(
            "Expected ConvTranspose2d [C_in, C_out, 4, 4] at {w_key}, got {:?}",
            meta.shape
        );
    }
    let c_in = meta.shape[0];
    let c_out = meta.shape[1];
    let w_f32 = st.read_f32_vec(&w_key)?;

    // Output channels ordered as `[co, sub_y (0..2), sub_x (0..2)]` for standard `PixelShuffle(2)`.
    // For `(sub_y, sub_x)`:
    //   sub=0: dy=-1 -> ky=3, dy=0 -> ky=1, dy=+1 -> none
    //   sub=1: dy=-1 -> none, dy=0 -> ky=2, dy=+1 -> ky=0
    let map_k = |sub: usize, d_idx: usize| -> Option<usize> {
        match (sub, d_idx) {
            (0, 0) => Some(3),
            (0, 1) => Some(1),
            (1, 1) => Some(2),
            (1, 2) => Some(0),
            _ => None,
        }
    };

    let ps_c_out = c_out * 4;
    let row_elems = 9 * c_in;
    let mut nhwc_bf16 = vec![0u16; ps_c_out * row_elems];
    for co in 0..c_out {
        for sy in 0..2usize {
            for sx in 0..2usize {
                let out_ch = (co * 2 + sy) * 2 + sx;
                let dst_row = &mut nhwc_bf16[out_ch * row_elems..(out_ch + 1) * row_elems];
                for dy_i in 0..3usize {
                    let Some(ky) = map_k(sy, dy_i) else {
                        continue;
                    };
                    for dx_i in 0..3usize {
                        let Some(kx) = map_k(sx, dx_i) else {
                            continue;
                        };
                        let k3_idx = dy_i * 3 + dx_i;
                        for ci in 0..c_in {
                            let src_idx = ((ci * c_out + co) * 4 + ky) * 4 + kx;
                            dst_row[k3_idx * c_in + ci] = bf16::from_f32(w_f32[src_idx]).to_bits();
                        }
                    }
                }
            }
        }
    }
    let w_bf16_off = builder.push_aligned(bytemuck::cast_slice::<_, u8>(&nhwc_bf16));

    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        let b_raw = st.read_f32_vec(&b_key)?;
        if b_raw.len() != c_out {
            bail!("Bias len {} != c_out {c_out} at {b_key}", b_raw.len());
        }
        let mut b_exp = Vec::with_capacity(ps_c_out);
        for &bv in &b_raw {
            b_exp.extend_from_slice(&[bv, bv, bv, bv]);
        }
        Some(builder.push_pod(&b_exp))
    } else {
        None
    };

    Ok(Conv2dNhwcSpec {
        c_in,
        c_out: ps_c_out,
        kh: 3,
        kw: 3,
        w_bf16_off,
        bias_f32_off,
    })
}

fn pack_tiny_block(
    st: &SafetensorsFile,
    prefix: &str,
    act: TaeAct,
    builder: &mut impl BlobSink,
) -> Result<TaeTinyBlockSpec> {
    let has_pool = st.contains(&format!("{prefix}.pool.0.weight"));
    let (pool_in, pool_gn, pool_out) = if has_pool {
        (
            Some(pack_conv2d_nhwc_bf16(
                st,
                &format!("{prefix}.pool.0"),
                builder,
            )?),
            Some(pack_gn_spec(
                st,
                &format!("{prefix}.pool.1"),
                4,
                1e-6,
                builder,
            )?),
            Some(pack_conv2d_nhwc_bf16(
                st,
                &format!("{prefix}.pool.3"),
                builder,
            )?),
        )
    } else {
        (None, None, None)
    };
    let conv0 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.0"), builder)?;
    let conv2 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.2"), builder)?;
    let conv4 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.4"), builder)?;
    let skip = if st.contains(&format!("{prefix}.skip.weight")) {
        Some(pack_conv2d_nhwc_bf16(
            st,
            &format!("{prefix}.skip"),
            builder,
        )?)
    } else {
        None
    };
    Ok(TaeTinyBlockSpec {
        pool_in,
        pool_gn,
        pool_out,
        conv0,
        conv2,
        conv4,
        skip,
        act,
    })
}

fn pack_taehv_mem_block(
    st: &SafetensorsFile,
    prefix: &str,
    act: TaeAct,
    builder: &mut impl BlobSink,
) -> Result<TaehvMemBlockSpec> {
    let conv0 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.0"), builder)?;
    let conv2 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.2"), builder)?;
    let conv4 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv.4"), builder)?;
    let skip = if st.contains(&format!("{prefix}.skip.weight")) {
        Some(pack_conv2d_nhwc_bf16(
            st,
            &format!("{prefix}.skip"),
            builder,
        )?)
    } else {
        None
    };
    Ok(TaehvMemBlockSpec {
        c_in: conv0.c_in / 2,
        c_out: conv4.c_out,
        conv0,
        conv2,
        conv4,
        skip,
        act,
    })
}

pub struct TinyAutoEncoderEngine {
    backend: Arc<CudaBackend>,
    variant: TaeVariantKind,
    z_channels: usize,
    spatial_ratio: usize,
    temporal_ratio: usize,
    vae_scale: f32,
    vae_shift: f32,
    per_ch_mean: Option<Vec<f32>>,
    per_ch_std: Option<Vec<f32>>,
    dec_2d: Option<Tae2dDecoderSpec>,
    enc_2d: Option<Tae2dEncoderSpec>,
    dec_3d: Option<TaehvDecoderSpec>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    parked: bool,
}

impl TinyAutoEncoderEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_scale_override(backend, ckpt_path, None, None)
    }

    pub fn load_with_scale_override(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        scale_override: Option<f32>,
        shift_override: Option<f32>,
    ) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)?;
        let fname_lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let mut builder = BlobBuilder::with_capacity(32 << 20);

        // Case 1: HuggingFace `fal/FLUX.2-Tiny-AutoEncoder.safetensors`
        if st.contains("extra_decoder.weight") && st.contains("tiny_vae.decoder.layers.0.weight") {
            let extra_dec = pack_conv_transpose2d_k4s2p1_as_ps2_conv3x3_nhwc_bf16(
                &st,
                "extra_decoder",
                &mut builder,
            )?;
            let res_dec_conv0 = pack_conv2d_nhwc_bf16(&st, "residual_decoder.0", &mut builder)?;
            let res_dec_gn = pack_gn_spec(&st, "residual_decoder.1", 8, 1e-5, &mut builder)?;
            let res_dec_conv3 = pack_conv2d_nhwc_bf16(&st, "residual_decoder.3", &mut builder)?;

            let (extra_enc, re0, regn, re3) = if st.contains("extra_encoder.weight") {
                (
                    Some(pack_conv2d_nhwc_bf16(&st, "extra_encoder", &mut builder)?),
                    Some(pack_conv2d_nhwc_bf16(
                        &st,
                        "residual_encoder.0",
                        &mut builder,
                    )?),
                    Some(pack_gn_spec(
                        &st,
                        "residual_encoder.1",
                        8,
                        1e-5,
                        &mut builder,
                    )?),
                    Some(pack_conv2d_nhwc_bf16(
                        &st,
                        "residual_encoder.3",
                        &mut builder,
                    )?),
                )
            } else {
                (None, None, None, None)
            };

            let dp = "tiny_vae.decoder.layers";
            let conv_in = pack_conv2d_nhwc_bf16(&st, &format!("{dp}.0"), &mut builder)?;
            let stages = vec![
                Tae2dDecoderStage {
                    blocks: vec![
                        pack_tiny_block(&st, &format!("{dp}.2"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.3"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.4"), TaeAct::Silu, &mut builder)?,
                    ],
                    upsample_conv: Some(pack_conv2d_nhwc_bf16(
                        &st,
                        &format!("{dp}.6"),
                        &mut builder,
                    )?),
                },
                Tae2dDecoderStage {
                    blocks: vec![
                        pack_tiny_block(&st, &format!("{dp}.7"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.8"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.9"), TaeAct::Silu, &mut builder)?,
                    ],
                    upsample_conv: Some(pack_conv2d_nhwc_bf16(
                        &st,
                        &format!("{dp}.11"),
                        &mut builder,
                    )?),
                },
                Tae2dDecoderStage {
                    blocks: vec![
                        pack_tiny_block(&st, &format!("{dp}.12"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.13"), TaeAct::Silu, &mut builder)?,
                        pack_tiny_block(&st, &format!("{dp}.14"), TaeAct::Silu, &mut builder)?,
                    ],
                    upsample_conv: Some(pack_conv2d_nhwc_bf16(
                        &st,
                        &format!("{dp}.16"),
                        &mut builder,
                    )?),
                },
            ];
            let final_block =
                pack_tiny_block(&st, &format!("{dp}.17"), TaeAct::Silu, &mut builder)?;
            let conv_out = pack_conv2d_nhwc_bf16(&st, &format!("{dp}.18"), &mut builder)?;

            let enc_2d = if st.contains("tiny_vae.encoder.layers.0.weight") {
                let ep = "tiny_vae.encoder.layers";
                Some(Tae2dEncoderSpec {
                    in_channels: 3,
                    z_raw_channels: 32,
                    patch_size: 1,
                    act: TaeAct::Silu,
                    conv_in: pack_conv2d_nhwc_bf16(&st, &format!("{ep}.0"), &mut builder)?,
                    first_block: pack_tiny_block(
                        &st,
                        &format!("{ep}.1"),
                        TaeAct::Silu,
                        &mut builder,
                    )?,
                    stages: vec![
                        Tae2dEncoderStage {
                            downsample_conv: Some(pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{ep}.2"),
                                &mut builder,
                            )?),
                            blocks: vec![
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.3"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.4"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.5"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                            ],
                        },
                        Tae2dEncoderStage {
                            downsample_conv: Some(pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{ep}.6"),
                                &mut builder,
                            )?),
                            blocks: vec![
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.7"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.8"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.9"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                            ],
                        },
                        Tae2dEncoderStage {
                            downsample_conv: Some(pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{ep}.10"),
                                &mut builder,
                            )?),
                            blocks: vec![
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.11"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.12"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                                pack_tiny_block(
                                    &st,
                                    &format!("{ep}.13"),
                                    TaeAct::Silu,
                                    &mut builder,
                                )?,
                            ],
                        },
                    ],
                    conv_out: pack_conv2d_nhwc_bf16(&st, &format!("{ep}.14"), &mut builder)?,
                })
            } else {
                None
            };

            let dec_2d = Tae2dDecoderSpec {
                z_raw_channels: 32,
                out_channels: conv_out.c_out,
                patch_size: 1,
                clamp_before_conv_in: true,
                act: TaeAct::Silu,
                conv_in,
                stages,
                final_block,
                conv_out,
                fal_extra: Some(FalFlux2ExtraSpec {
                    extra_encoder: extra_enc,
                    res_enc_conv0: re0,
                    res_enc_gn: regn,
                    res_enc_conv3: re3,
                    extra_decoder_ps2: extra_dec,
                    res_dec_conv0,
                    res_dec_gn,
                    res_dec_conv3,
                }),
            };

            return Self::finish_build(
                backend,
                &st,
                builder,
                TaeVariantKind::FalFlux2Tiny,
                128,
                16,
                1,
                scale_override.unwrap_or(1.0),
                shift_override.unwrap_or(0.0),
                None,
                None,
                Some(dec_2d),
                enc_2d,
                None,
            );
        }

        // Case 2: Video `TAEHV` / `TAEW2_1` / `lighttaew2_2` / `lighttaehy1_5` / `TAELTX`
        // Detected by `decoder.7.conv.weight` (`TGrow`) + `decoder.3.conv.0.weight` with `2*256 = 512` input channels!
        if st.contains("decoder.7.conv.weight") && st.contains("decoder.3.conv.0.weight") {
            let conv_in = pack_conv2d_nhwc_bf16(&st, "decoder.1", &mut builder)?;
            let z_ch = conv_in.c_in;
            let is_hy15 = z_ch == 32;
            let act = if is_hy15 {
                TaeAct::LeakyRelu02
            } else {
                TaeAct::Relu
            };

            let up_specs = [(3usize, 7usize, 8usize), (9, 13, 14), (15, 19, 20)];
            let mut stages = Vec::with_capacity(3);
            let mut t_upscale_total = 1usize;
            for &(mb_start, tgrow_idx, sconv_idx) in &up_specs {
                let mut mbs = Vec::with_capacity(3);
                for k in 0..3 {
                    mbs.push(pack_taehv_mem_block(
                        &st,
                        &format!("decoder.{}", mb_start + k),
                        act,
                        &mut builder,
                    )?);
                }
                let tgrow =
                    pack_conv2d_nhwc_bf16(&st, &format!("decoder.{tgrow_idx}.conv"), &mut builder)?;
                let tf = (tgrow.c_out / tgrow.c_in).max(1);
                t_upscale_total *= tf;
                let sconv =
                    pack_conv2d_nhwc_bf16(&st, &format!("decoder.{sconv_idx}"), &mut builder)?;
                stages.push(TaehvUpStage {
                    mem_blocks: mbs,
                    tgrow_conv: tgrow,
                    t_factor: tf,
                    spatial_conv: sconv,
                });
            }

            // Tail after `decoder.20`: either `21: act -> 22: conv_out` (`taehv` / `taew2_1`) or extra `MemBlock`s before `conv_out`.
            let mut tail_mbs = Vec::new();
            let mut cursor = 21usize;
            while st.contains(&format!("decoder.{cursor}.conv.0.weight")) {
                tail_mbs.push(pack_taehv_mem_block(
                    &st,
                    &format!("decoder.{cursor}"),
                    act,
                    &mut builder,
                )?);
                cursor += 1;
            }
            let conv_out_idx = if st.contains(&format!("decoder.{cursor}.weight")) {
                cursor
            } else {
                cursor + 1
            };
            let conv_out =
                pack_conv2d_nhwc_bf16(&st, &format!("decoder.{conv_out_idx}"), &mut builder)?;
            let patch_sq = (conv_out.c_out / 3).max(1);
            let patch_size = (patch_sq as f64).sqrt().round() as usize;
            let spatial_ratio = 8 * patch_size;

            let default_scale = if is_hy15 {
                1.03682
            } else if z_ch == 16 && fname_lower.contains("taehv") {
                0.476986
            } else {
                1.0
            };

            let dec_3d = TaehvDecoderSpec {
                z_channels: z_ch,
                patch_size,
                act,
                output_is_pm1: is_hy15,
                t_upscale_total,
                conv_in,
                stages,
                tail_mem_blocks: tail_mbs,
                conv_out,
            };

            return Self::finish_build(
                backend,
                &st,
                builder,
                TaeVariantKind::VideoTaehv3d,
                z_ch,
                spatial_ratio,
                t_upscale_total,
                scale_override.unwrap_or(default_scale),
                shift_override.unwrap_or(0.0),
                None,
                None,
                None,
                None,
                Some(dec_3d),
            );
        }

        // Case 3: ComfyUI 2D `TAESD` / `TAESDXL` / `TAESD3` / `TAEF1` / `TAEF2` / `TAEQI2_1`
        let dec_pfx = if st.contains("taesd_decoder.1.weight") {
            "taesd_decoder."
        } else if st.contains("decoder.1.weight") {
            "decoder."
        } else if st.contains("1.weight") {
            ""
        } else {
            bail!("Unrecognized TAE* checkpoint layout in {}", path.display());
        };

        let conv_in = pack_conv2d_nhwc_bf16(&st, &format!("{dec_pfx}1"), &mut builder)?;
        let z_raw = conv_in.c_in;
        let stages = vec![
            Tae2dDecoderStage {
                blocks: vec![
                    pack_tiny_block(&st, &format!("{dec_pfx}3"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}4"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}5"), TaeAct::Relu, &mut builder)?,
                ],
                upsample_conv: Some(pack_conv2d_nhwc_bf16(
                    &st,
                    &format!("{dec_pfx}7"),
                    &mut builder,
                )?),
            },
            Tae2dDecoderStage {
                blocks: vec![
                    pack_tiny_block(&st, &format!("{dec_pfx}8"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}9"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}10"), TaeAct::Relu, &mut builder)?,
                ],
                upsample_conv: Some(pack_conv2d_nhwc_bf16(
                    &st,
                    &format!("{dec_pfx}12"),
                    &mut builder,
                )?),
            },
            Tae2dDecoderStage {
                blocks: vec![
                    pack_tiny_block(&st, &format!("{dec_pfx}13"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}14"), TaeAct::Relu, &mut builder)?,
                    pack_tiny_block(&st, &format!("{dec_pfx}15"), TaeAct::Relu, &mut builder)?,
                ],
                upsample_conv: Some(pack_conv2d_nhwc_bf16(
                    &st,
                    &format!("{dec_pfx}17"),
                    &mut builder,
                )?),
            },
        ];
        let final_block =
            pack_tiny_block(&st, &format!("{dec_pfx}18"), TaeAct::Relu, &mut builder)?;
        let conv_out = pack_conv2d_nhwc_bf16(&st, &format!("{dec_pfx}19"), &mut builder)?;

        let has_gn_pool = stages[0].blocks[0].pool_gn.is_some();
        let patch_size = if z_raw == 32 && has_gn_pool { 2 } else { 1 };
        let z_ext = z_raw * patch_size * patch_size;
        let spatial_ratio = 8 * patch_size;

        let ckpt_scale = st
            .contains("vae_scale")
            .then(|| st.read_f32_vec("vae_scale").ok())
            .flatten()
            .and_then(|v| v.first().copied());
        let ckpt_shift = st
            .contains("vae_shift")
            .then(|| st.read_f32_vec("vae_shift").ok())
            .flatten()
            .and_then(|v| v.first().copied());

        let (def_scale, def_shift) = if z_ext == 128 {
            (1.0, 0.0)
        } else if z_ext == 16 && fname_lower.contains("sd3") {
            (1.5305, 0.0609)
        } else if z_ext == 16 {
            (0.3611, 0.1159)
        } else if fname_lower.contains("xl") {
            (0.13025, 0.0)
        } else {
            (0.18215, 0.0)
        };

        let dec_2d = Tae2dDecoderSpec {
            z_raw_channels: z_raw,
            out_channels: conv_out.c_out,
            patch_size,
            clamp_before_conv_in: true,
            act: TaeAct::Relu,
            conv_in,
            stages,
            final_block,
            conv_out,
            fal_extra: None,
        };

        Self::finish_build(
            backend,
            &st,
            builder,
            TaeVariantKind::ComfyTaesd2d,
            z_ext,
            spatial_ratio,
            1,
            scale_override.or(ckpt_scale).unwrap_or(def_scale),
            shift_override.or(ckpt_shift).unwrap_or(def_shift),
            None,
            None,
            Some(dec_2d),
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_build(
        backend: &Arc<CudaBackend>,
        st: &SafetensorsFile,
        builder: BlobBuilder,
        variant: TaeVariantKind,
        z_channels: usize,
        spatial_ratio: usize,
        temporal_ratio: usize,
        vae_scale: f32,
        vae_shift: f32,
        per_ch_mean: Option<Vec<f32>>,
        per_ch_std: Option<Vec<f32>>,
        dec_2d: Option<Tae2dDecoderSpec>,
        enc_2d: Option<Tae2dEncoderSpec>,
        dec_3d: Option<TaehvDecoderSpec>,
    ) -> Result<Self> {
        let weights_vmm = upload_blob_vmm(backend, st, builder)?;
        let weights_mirror = None;
        Ok(Self {
            backend: Arc::clone(backend),
            variant,
            z_channels,
            spatial_ratio,
            temporal_ratio,
            vae_scale,
            vae_shift,
            per_ch_mean,
            per_ch_std,
            dec_2d,
            enc_2d,
            dec_3d,
            weights_vmm,
            weights_mirror,
            scratch_vmm: None,
            scratch_cap: 0,
            parked: false,
        })
    }

    pub fn variant(&self) -> TaeVariantKind {
        self.variant
    }

    pub fn z_channels(&self) -> usize {
        self.z_channels
    }

    pub fn spatial_ratio(&self) -> usize {
        self.spatial_ratio
    }

    pub fn temporal_ratio(&self) -> usize {
        self.temporal_ratio
    }

    fn ensure_scratch(&mut self, needed_bytes: usize) -> Result<*mut u8> {
        let aligned = (needed_bytes + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            self.scratch_vmm = None;
            let vmm = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(vmm);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Decodes 2D `[B, C_z, H_lat, W_lat]` or 3D `[B, C_z, T_lat, H_lat, W_lat]` latents into
    /// `[0, 1]` RGB/RGBA pixels (`[B, C_out, H_px, W_px]` or `[B, C_out, T_px, H_px, W_px]`).
    pub fn decode_f32(
        &mut self,
        latent: &[f32],
        shape: &[usize],
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        match self.variant {
            TaeVariantKind::FalFlux2Tiny | TaeVariantKind::ComfyTaesd2d => {
                let (b, c, h, w) = match shape {
                    &[b, c, h, w] => (b, c, h, w),
                    &[b, c, 1, h, w] => (b, c, h, w),
                    other => bail!(
                        "2D TAE decode expected 4D [B,C,H,W] (or F=1 5D), got {:?}",
                        other
                    ),
                };
                if c != self.z_channels {
                    bail!("TAE expected z_channels={}, got {c}", self.z_channels);
                }
                let out = self.decode_2d_inner(latent, b, h, w)?;
                let out_c = self.dec_2d.as_ref().unwrap().out_channels;
                Ok((
                    out,
                    vec![b, out_c, h * self.spatial_ratio, w * self.spatial_ratio],
                ))
            }
            TaeVariantKind::VideoTaehv3d => {
                let (b, c, t, h, w) = match shape {
                    &[b, c, t, h, w] => (b, c, t, h, w),
                    &[b, c, h, w] => (b, c, 1usize, h, w),
                    other => bail!("3D Video TAE decode expected [B,C,T,H,W], got {:?}", other),
                };
                if c != self.z_channels {
                    bail!("Video TAE expected z_channels={}, got {c}", self.z_channels);
                }
                self.decode_3d_inner(latent, b, t, h, w)
            }
        }
    }

    unsafe fn apply_act_gpu_bf16(
        backend: &CudaBackend,
        ptr_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        elems: usize,
        act: TaeAct,
    ) {
        let stream = backend.compute_stream();
        let n = elems as i64;
        match act {
            TaeAct::Relu => {
                dk_relu_bf16(ptr_bf16, ptr_bf16, n, stream);
            }
            TaeAct::Silu => {
                dk_silu_bf16(ptr_bf16, ptr_bf16, n, stream);
            }
            TaeAct::LeakyRelu02 => {
                dk_relu_bf16(ptr_bf16, scratch_bf16, n, stream);
                dk_scale_bf16(ptr_bf16, 0.2, n, stream);
                dk_scaled_add_bf16(ptr_bf16, scratch_bf16, 0.8, n, stream);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_tiny_block(
        backend: &CudaBackend,
        blk: &TaeTinyBlockSpec,
        w_base: *const u8,
        cur: *mut c_void,
        tmp1: *mut c_void,
        tmp2: *mut c_void,
        im2col: *mut c_void,
        out: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let hw = h * w;
        let x_in = if let (Some(p_in), Some(pgn), Some(p_out)) =
            (&blk.pool_in, &blk.pool_gn, &blk.pool_out)
        {
            exec_conv2d_nhwc_bf16(
                backend,
                p_in,
                w_base,
                cur,
                im2col,
                tmp1,
                std::ptr::null(),
                0.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            dk_groupnorm_silu_nhwc_bf16(
                tmp1,
                w_base.add(pgn.w_f32_off) as *const f32,
                w_base.add(pgn.b_f32_off) as *const f32,
                tmp2,
                n as i32,
                hw as i32,
                pgn.channels as i32,
                pgn.num_groups as i32,
                pgn.eps,
                0,
                stream,
            );
            Self::apply_act_gpu_bf16(backend, tmp2, tmp1, n * hw * pgn.channels, TaeAct::Relu);
            exec_conv2d_nhwc_bf16(
                backend, p_out, w_base, tmp2, im2col, tmp1, cur, 1.0, n, h, w, h, w, 1, 1, 0, 0,
            )?;
            tmp1
        } else {
            cur
        };

        exec_conv2d_nhwc_bf16(
            backend,
            &blk.conv0,
            w_base,
            x_in,
            im2col,
            tmp2,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        Self::apply_act_gpu_bf16(backend, tmp2, out, n * hw * blk.conv0.c_out, blk.act);
        exec_conv2d_nhwc_bf16(
            backend,
            &blk.conv2,
            w_base,
            tmp2,
            im2col,
            out,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        Self::apply_act_gpu_bf16(backend, out, tmp2, n * hw * blk.conv2.c_out, blk.act);

        let skip_ptr = if let Some(sk) = &blk.skip {
            exec_conv2d_nhwc_bf16(
                backend,
                sk,
                w_base,
                x_in,
                im2col,
                tmp2,
                std::ptr::null(),
                0.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            tmp2
        } else {
            x_in
        };

        exec_conv2d_nhwc_bf16(
            backend, &blk.conv4, w_base, out, im2col, tmp1, skip_ptr, 1.0, n, h, w, h, w, 1, 1, 1,
            1,
        )?;
        dinkster_hal::d2d_copy_async(out, tmp1, n * hw * blk.conv4.c_out * 2, stream)?;
        Self::apply_act_gpu_bf16(backend, out, tmp1, n * hw * blk.conv4.c_out, blk.act);
        Ok(())
    }

    fn decode_2d_inner(
        &mut self,
        latent: &[f32],
        b: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let dec = self.dec_2d.as_ref().unwrap().clone();
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        let (mut cur_h, mut cur_w) = (h_lat * dec.patch_size, w_lat * dec.patch_size);
        let mut z_pre = Vec::new();
        if dec.fal_extra.is_some() {
            // `fal/FLUX.2-Tiny-AutoEncoder` takes `[B, 128, H/16, W/16]` directly into `extra_decoder`.
            z_pre.extend_from_slice(latent);
        } else if dec.patch_size == 2 {
            // Unpatchify `[B, 128, H, W]` -> `[B, 32, 2H, 2W]` + scale/shift + `tanh(z/3)*3`.
            z_pre.resize(b * dec.z_raw_channels * cur_h * cur_w, 0.0);
            for bi in 0..b {
                for co in 0..dec.z_raw_channels {
                    for py in 0..2 {
                        for px in 0..2 {
                            let ci = (co * 2 + py) * 2 + px;
                            for y in 0..h_lat {
                                for x in 0..w_lat {
                                    let v = (latent[((bi * 128 + ci) * h_lat + y) * w_lat + x]
                                        - self.vae_shift)
                                        * self.vae_scale;
                                    let clamped = (v / 3.0).tanh() * 3.0;
                                    z_pre[((bi * dec.z_raw_channels + co) * cur_h
                                        + (2 * y + py))
                                        * cur_w
                                        + (2 * x + px)] = clamped;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            z_pre.reserve(latent.len());
            for (idx, &val) in latent.iter().enumerate() {
                let c = (idx / (h_lat * w_lat)) % self.z_channels;
                let unnorm = if let (Some(m), Some(sd)) = (&self.per_ch_mean, &self.per_ch_std) {
                    val * sd[c] + m[c]
                } else {
                    (val - self.vae_shift) * self.vae_scale
                };
                let clamped = if dec.clamp_before_conv_in {
                    (unnorm / 3.0).tanh() * 3.0
                } else {
                    unnorm
                };
                z_pre.push(clamped);
            }
        }

        let out_h = h_lat * self.spatial_ratio;
        let out_w = w_lat * self.spatial_ratio;
        let max_feat_elems = b * out_h * out_w * 256;
        let align = |x: usize| (x + 4095) & !4095;
        let slot_bytes = align(max_feat_elems * 2);
        let im2col_bytes = align(IM2COL_TILE_CAP_BYTES);
        let in_f32_bytes = align(z_pre.len() * 4);
        let out_f32_bytes = align(b * dec.out_channels * out_h * out_w * 4);
        let total_ws = slot_bytes * 4 + im2col_bytes + in_f32_bytes.max(out_f32_bytes);
        let ws_base = self.ensure_scratch(total_ws)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let mut host_staging: Vec<u16> = Vec::new();

        unsafe {
            let mut cur = ws_base as *mut c_void;
            let mut nxt = ws_base.add(slot_bytes) as *mut c_void;
            let tmp1 = ws_base.add(slot_bytes * 2) as *mut c_void;
            let tmp2 = ws_base.add(slot_bytes * 3) as *mut c_void;
            let im2col = ws_base.add(slot_bytes * 4) as *mut c_void;
            let io_f32 = ws_base.add(slot_bytes * 4 + im2col_bytes) as *mut c_void;

            backend.h2d_copy_sync(
                io_f32,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&z_pre).as_ptr() as *const c_void) as *const u8,
                    z_pre.len() * 4,
                ),
            )?;

            if let Some(fal) = &dec.fal_extra {
                // `z` is `[B, 128, h_lat, w_lat]` -> NHWC -> `extra_decoder_ps2` -> PixelShuffle(2) `[B, 2*h_lat, 2*w_lat, 32]`
                dk_nchw_to_nhwc_bf16(
                    io_f32,
                    cur,
                    b as i32,
                    128,
                    (h_lat * w_lat) as i32,
                    0,
                    stream,
                );
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &fal.extra_decoder_ps2,
                    w_base,
                    cur,
                    im2col,
                    nxt,
                    std::ptr::null(),
                    0.0,
                    b,
                    h_lat,
                    w_lat,
                    h_lat,
                    w_lat,
                    1,
                    1,
                    1,
                    1,
                )?;
                // Rearrange NHWC `[B, h_lat, w_lat, 32*2*2]` -> `[B, 2*h_lat, 2*w_lat, 32]` on host staging cleanly
                let ps_elems = b * h_lat * w_lat * 128;
                host_staging.resize(ps_elems, 0);
                backend.d2h_copy_sync(
                    std::slice::from_raw_parts_mut(
                        (bytemuck::cast_slice_mut::<_, u8>(&mut host_staging[..ps_elems])
                            .as_mut_ptr() as *mut c_void) as *mut u8,
                        ps_elems * 2,
                    ),
                    nxt,
                )?;
                backend.sync_compute()?;
                cur_h = h_lat * 2;
                cur_w = w_lat * 2;
                let mut unshuf = vec![0u16; ps_elems];
                for bi in 0..b {
                    for y in 0..h_lat {
                        for x in 0..w_lat {
                            let src_pix = &host_staging[((bi * h_lat + y) * w_lat + x) * 128
                                ..((bi * h_lat + y) * w_lat + x + 1) * 128];
                            for co in 0..32 {
                                for sy in 0..2 {
                                    for sx in 0..2 {
                                        let ch = (co * 2 + sy) * 2 + sx;
                                        unshuf[(((bi * cur_h + (2 * y + sy)) * cur_w
                                            + (2 * x + sx))
                                            * 32)
                                            + co] = src_pix[ch];
                                    }
                                }
                            }
                        }
                    }
                }
                backend.h2d_copy_sync(
                    cur,
                    std::slice::from_raw_parts(
                        (bytemuck::cast_slice::<_, u8>(&unshuf).as_ptr() as *const c_void)
                            as *const u8,
                        ps_elems * 2,
                    ),
                )?;
                // `residual_decoder`: `conv0 -> GN(8,32)+SiLU -> conv3 + decompressed -> tanh(x/3)*3`
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &fal.res_dec_conv0,
                    w_base,
                    cur,
                    im2col,
                    tmp1,
                    std::ptr::null(),
                    0.0,
                    b,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    1,
                    1,
                )?;
                dk_groupnorm_silu_nhwc_bf16(
                    tmp1,
                    w_base.add(fal.res_dec_gn.w_f32_off) as *const f32,
                    w_base.add(fal.res_dec_gn.b_f32_off) as *const f32,
                    tmp2,
                    b as i32,
                    (cur_h * cur_w) as i32,
                    32,
                    8,
                    fal.res_dec_gn.eps,
                    1,
                    stream,
                );
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &fal.res_dec_conv3,
                    w_base,
                    tmp2,
                    im2col,
                    nxt,
                    cur,
                    1.0,
                    b,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    1,
                    1,
                )?;
                let enh_elems = b * cur_h * cur_w * 32;
                backend.d2h_copy_sync(
                    std::slice::from_raw_parts_mut(
                        (bytemuck::cast_slice_mut::<_, u8>(&mut unshuf[..enh_elems]).as_mut_ptr()
                            as *mut c_void) as *mut u8,
                        enh_elems * 2,
                    ),
                    nxt,
                )?;
                backend.sync_compute()?;
                for slot in &mut unshuf[..enh_elems] {
                    let v = bf16::from_bits(*slot).to_f32();
                    *slot = bf16::from_f32((v / 3.0).tanh() * 3.0).to_bits();
                }
                backend.h2d_copy_sync(
                    cur,
                    std::slice::from_raw_parts(
                        (bytemuck::cast_slice::<_, u8>(&unshuf[..enh_elems]).as_ptr()
                            as *const c_void) as *const u8,
                        enh_elems * 2,
                    ),
                )?;
            } else {
                dk_nchw_to_nhwc_bf16(
                    io_f32,
                    cur,
                    b as i32,
                    dec.z_raw_channels as i32,
                    (cur_h * cur_w) as i32,
                    0,
                    stream,
                );
            }

            // `conv_in` + `act`
            exec_conv2d_nhwc_bf16(
                &backend,
                &dec.conv_in,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);
            Self::apply_act_gpu_bf16(
                &backend,
                cur,
                tmp1,
                b * cur_h * cur_w * dec.conv_in.c_out,
                dec.act,
            );

            for stg in &dec.stages {
                for blk in &stg.blocks {
                    Self::exec_tiny_block(
                        &backend, blk, w_base, cur, tmp1, tmp2, im2col, nxt, b, cur_h, cur_w,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }
                if let Some(up_conv) = &stg.upsample_conv {
                    dk_upsample2x_nearest_nhwc_bf16(
                        cur,
                        tmp1,
                        b as i32,
                        cur_h as i32,
                        cur_w as i32,
                        up_conv.c_in as i32,
                        stream,
                    );
                    cur_h *= 2;
                    cur_w *= 2;
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        up_conv,
                        w_base,
                        tmp1,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        b,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }
            }

            Self::exec_tiny_block(
                &backend,
                &dec.final_block,
                w_base,
                cur,
                tmp1,
                tmp2,
                im2col,
                nxt,
                b,
                cur_h,
                cur_w,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            exec_conv2d_nhwc_bf16(
                &backend,
                &dec.conv_out,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(
                nxt,
                io_f32,
                b as i32,
                dec.out_channels as i32,
                (cur_h * cur_w) as i32,
                0,
                stream,
            );
            let out_elems = b * dec.out_channels * cur_h * cur_w;
            let mut rgb = vec![0.0f32; out_elems];
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut rgb).as_mut_ptr() as *mut c_void)
                        as *mut u8,
                    out_elems * 4,
                ),
                io_f32,
            )?;
            backend.sync_compute()?;
            for v in &mut rgb {
                *v = v.clamp(0.0, 1.0);
            }
            Ok(rgb)
        }
    }

    /// Encodes a 2D image `[B, C_in, H_img, W_img]` in `[0, 1]` into latent `[B, z_channels, H_lat, W_lat]`.
    pub fn encode_2d_nchw_01(
        &mut self,
        img_01: &[f32],
        b: usize,
        h_img: usize,
        w_img: usize,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let Some(enc) = self.enc_2d.as_ref().cloned() else {
            bail!("This TAE checkpoint only bundles decoder weights (`encode_2d_nchw_01` unavailable)");
        };
        let expected = b * enc.in_channels * h_img * w_img;
        if img_01.len() != expected {
            bail!(
                "TAE 2D encode: img_01 len {} != expected {} ([{}, {}, {}, {}])",
                img_01.len(),
                expected,
                b,
                enc.in_channels,
                h_img,
                w_img
            );
        }
        if h_img % self.spatial_ratio != 0 || w_img % self.spatial_ratio != 0 {
            bail!(
                "TAE 2D encode: (H={}, W={}) must be divisible by spatial_ratio={}",
                h_img,
                w_img,
                self.spatial_ratio
            );
        }
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        let max_c = 256usize;
        let slot_bytes = ((b * h_img * w_img * max_c * 2) + 255) & !255;
        let im2col_bytes = ((IM2COL_TILE_CAP_BYTES + 255) & !255).max(8 << 20);
        let io_f32_bytes = ((expected.max(b * self.z_channels * h_img * w_img) * 4) + 255) & !255;
        let total_ws = slot_bytes * 4 + im2col_bytes + io_f32_bytes;
        let ws_base = self.ensure_scratch(total_ws)? as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        let mut cur_h = h_img;
        let mut cur_w = w_img;
        unsafe {
            let mut cur = ws_base as *mut c_void;
            let mut nxt = ws_base.add(slot_bytes) as *mut c_void;
            let tmp1 = ws_base.add(slot_bytes * 2) as *mut c_void;
            let tmp2 = ws_base.add(slot_bytes * 3) as *mut c_void;
            let im2col = ws_base.add(slot_bytes * 4) as *mut c_void;
            let io_f32 = ws_base.add(slot_bytes * 4 + im2col_bytes) as *mut c_void;

            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(img_01))?;
            dk_nchw_to_nhwc_bf16(
                io_f32,
                cur,
                b as i32,
                enc.in_channels as i32,
                (cur_h * cur_w) as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &enc.conv_in,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);
            let _ = enc.act;

            Self::exec_tiny_block(
                &backend,
                &enc.first_block,
                w_base,
                cur,
                tmp1,
                tmp2,
                im2col,
                nxt,
                b,
                cur_h,
                cur_w,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            for stg in &enc.stages {
                if let Some(ds) = &stg.downsample_conv {
                    let nh = cur_h / 2;
                    let nw = cur_w / 2;
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        ds,
                        w_base,
                        cur,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        b,
                        cur_h,
                        cur_w,
                        nh,
                        nw,
                        2,
                        2,
                        1,
                        1,
                    )?;
                    cur_h = nh;
                    cur_w = nw;
                    std::mem::swap(&mut cur, &mut nxt);
                }
                for blk in &stg.blocks {
                    Self::exec_tiny_block(
                        &backend, blk, w_base, cur, tmp1, tmp2, im2col, nxt, b, cur_h, cur_w,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }
            }

            exec_conv2d_nhwc_bf16(
                &backend,
                &enc.conv_out,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            if let Some(fal) = self.dec_2d.as_ref().and_then(|d| d.fal_extra.as_ref()) {
                if let (Some(ex_enc), Some(re0), Some(regn), Some(re3)) = (
                    &fal.extra_encoder,
                    &fal.res_enc_conv0,
                    &fal.res_enc_gn,
                    &fal.res_enc_conv3,
                ) {
                    let nh = cur_h / 2;
                    let nw = cur_w / 2;
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        ex_enc,
                        w_base,
                        cur,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        b,
                        cur_h,
                        cur_w,
                        nh,
                        nw,
                        2,
                        2,
                        1,
                        1,
                    )?;
                    cur_h = nh;
                    cur_w = nw;
                    std::mem::swap(&mut cur, &mut nxt);
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        re0,
                        w_base,
                        cur,
                        im2col,
                        tmp1,
                        std::ptr::null(),
                        0.0,
                        b,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                    )?;
                    dk_groupnorm_silu_nhwc_bf16(
                        tmp1,
                        w_base.add(regn.w_f32_off) as *const f32,
                        w_base.add(regn.b_f32_off) as *const f32,
                        tmp2,
                        b as i32,
                        (cur_h * cur_w) as i32,
                        128,
                        8,
                        regn.eps,
                        1,
                        stream,
                    );
                    exec_conv2d_nhwc_bf16(
                        &backend, re3, w_base, tmp2, im2col, nxt, cur, 1.0, b, cur_h, cur_w, cur_h,
                        cur_w, 1, 1, 1, 1,
                    )?;
                    dk_nhwc_bf16_to_nchw(
                        nxt,
                        io_f32,
                        b as i32,
                        128,
                        (cur_h * cur_w) as i32,
                        0,
                        stream,
                    );
                    let out_elems = b * 128 * cur_h * cur_w;
                    let mut z = vec![0.0f32; out_elems];
                    backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut z), io_f32)?;
                    return Ok((z, vec![b, 128, cur_h, cur_w]));
                }
            }

            dk_nhwc_bf16_to_nchw(
                cur,
                io_f32,
                b as i32,
                enc.z_raw_channels as i32,
                (cur_h * cur_w) as i32,
                0,
                stream,
            );
            let raw_elems = b * enc.z_raw_channels * cur_h * cur_w;
            let mut z_raw = vec![0.0f32; raw_elems];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut z_raw), io_f32)?;

            if enc.patch_size == 2 {
                let oh = cur_h / 2;
                let ow = cur_w / 2;
                let mut z_out = vec![0.0f32; b * self.z_channels * oh * ow];
                for bi in 0..b {
                    for co in 0..enc.z_raw_channels {
                        for py in 0..2 {
                            for px in 0..2 {
                                let ci = (co * 2 + py) * 2 + px;
                                for y in 0..oh {
                                    for x in 0..ow {
                                        let v = z_raw[((bi * enc.z_raw_channels + co) * cur_h
                                            + (2 * y + py))
                                            * cur_w
                                            + (2 * x + px)];
                                        z_out[((bi * self.z_channels + ci) * oh + y) * ow + x] =
                                            v / self.vae_scale + self.vae_shift;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((z_out, vec![b, self.z_channels, oh, ow]))
            } else {
                for (idx, val) in z_raw.iter_mut().enumerate() {
                    let c = (idx / (cur_h * cur_w)) % self.z_channels;
                    if let (Some(m), Some(sd)) = (&self.per_ch_mean, &self.per_ch_std) {
                        *val = (*val - m[c]) / sd[c];
                    } else {
                        *val = *val / self.vae_scale + self.vae_shift;
                    }
                }
                Ok((z_raw, vec![b, self.z_channels, cur_h, cur_w]))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_taehv_mem_block(
        backend: &CudaBackend,
        mb: &TaehvMemBlockSpec,
        w_base: *const u8,
        cur_nt_hw_c: *mut c_void, // [B * T, H, W, C_in]
        tmp_past: *mut c_void,    // [B * T, H, W, C_in]
        tmp_cat: *mut c_void,     // [B * T, H, W, 2 * C_in]
        tmp_mid: *mut c_void,
        im2col: *mut c_void,
        out_nt_hw_c: *mut c_void,
        b: usize,
        t: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let frame_bytes = h * w * mb.c_in * 2;
        // Build `past`: frame 0 is zeros, frames `1..t` copy from `0..t-1` per batch item!
        dinkster_hal::memset_async(tmp_past, 0, b * t * frame_bytes, stream)?;
        if t > 1 {
            for bi in 0..b {
                let src_b = (cur_nt_hw_c as *const u8).add(bi * t * frame_bytes);
                let dst_b = (tmp_past as *mut u8).add((bi * t + 1) * frame_bytes);
                dinkster_hal::d2d_copy_async(
                    dst_b as *mut c_void,
                    src_b as *const c_void,
                    (t - 1) * frame_bytes,
                    stream,
                )?;
            }
        }
        let rows = (b * t * h * w) as i64;
        dk_concat_last_dim_bf16(
            cur_nt_hw_c,
            mb.c_in as i32,
            tmp_past,
            mb.c_in as i32,
            tmp_cat,
            rows,
            stream,
        );

        let nt = b * t;
        exec_conv2d_nhwc_bf16(
            backend,
            &mb.conv0,
            w_base,
            tmp_cat,
            im2col,
            tmp_mid,
            std::ptr::null(),
            0.0,
            nt,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        Self::apply_act_gpu_bf16(backend, tmp_mid, out_nt_hw_c, nt * h * w * mb.c_out, mb.act);
        exec_conv2d_nhwc_bf16(
            backend,
            &mb.conv2,
            w_base,
            tmp_mid,
            im2col,
            out_nt_hw_c,
            std::ptr::null(),
            0.0,
            nt,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        Self::apply_act_gpu_bf16(backend, out_nt_hw_c, tmp_mid, nt * h * w * mb.c_out, mb.act);

        let skip_ptr = if let Some(sk) = &mb.skip {
            exec_conv2d_nhwc_bf16(
                backend,
                sk,
                w_base,
                cur_nt_hw_c,
                im2col,
                tmp_past,
                std::ptr::null(),
                0.0,
                nt,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            tmp_past
        } else {
            cur_nt_hw_c
        };

        exec_conv2d_nhwc_bf16(
            backend,
            &mb.conv4,
            w_base,
            out_nt_hw_c,
            im2col,
            tmp_mid,
            skip_ptr,
            1.0,
            nt,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        dinkster_hal::d2d_copy_async(out_nt_hw_c, tmp_mid, nt * h * w * mb.c_out * 2, stream)?;
        Self::apply_act_gpu_bf16(backend, out_nt_hw_c, tmp_mid, nt * h * w * mb.c_out, mb.act);
        Ok(())
    }

    fn decode_3d_inner(
        &mut self,
        latent: &[f32], // [B, C_z, T_lat, H_lat, W_lat]
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let dec = self.dec_3d.as_ref().unwrap().clone();
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        // Permute `[B, C_z, T_lat, H_lat, W_lat]` -> `[B * T_lat, H_lat, W_lat, C_z]` BF16 with `tanh((z / scale) / 3) * 3`
        let inv_scale = 1.0f32 / self.vae_scale;
        let mut z_nhwc = vec![0u16; b * t_lat * h_lat * w_lat * dec.z_channels];
        for bi in 0..b {
            for ti in 0..t_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let dst_base =
                            (((bi * t_lat + ti) * h_lat + y) * w_lat + x) * dec.z_channels;
                        for ci in 0..dec.z_channels {
                            let src_idx =
                                (((bi * dec.z_channels + ci) * t_lat + ti) * h_lat + y) * w_lat + x;
                            let v = (latent[src_idx] * inv_scale - self.vae_shift) / 3.0;
                            z_nhwc[dst_base + ci] = bf16::from_f32(v.tanh() * 3.0).to_bits();
                        }
                    }
                }
            }
        }

        let max_t = t_lat * dec.t_upscale_total;
        let max_h = h_lat * 8;
        let max_w = w_lat * 8;
        let max_elems = b * max_t * max_h * max_w * 512;
        let align = |x: usize| (x + 4095) & !4095;
        let slot_bytes = align(max_elems * 2);
        let im2col_bytes = align(IM2COL_TILE_CAP_BYTES);
        let ws_base = self.ensure_scratch(slot_bytes * 5 + im2col_bytes)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let mut host_staging: Vec<u16> = Vec::new();

        let (mut cur_t, mut cur_h, mut cur_w) = (t_lat, h_lat, w_lat);
        let raw_nhwc = unsafe {
            let mut cur = ws_base as *mut c_void;
            let mut nxt = ws_base.add(slot_bytes) as *mut c_void;
            let tmp_past = ws_base.add(slot_bytes * 2) as *mut c_void;
            let tmp_cat = ws_base.add(slot_bytes * 3) as *mut c_void;
            let tmp_mid = ws_base.add(slot_bytes * 4) as *mut c_void;
            let im2col = ws_base.add(slot_bytes * 5) as *mut c_void;

            backend.h2d_copy_sync(
                cur,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&z_nhwc).as_ptr() as *const c_void) as *const u8,
                    z_nhwc.len() * 2,
                ),
            )?;

            exec_conv2d_nhwc_bf16(
                &backend,
                &dec.conv_in,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b * cur_t,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);
            Self::apply_act_gpu_bf16(
                &backend,
                cur,
                tmp_past,
                b * cur_t * cur_h * cur_w * dec.conv_in.c_out,
                dec.act,
            );

            for stg in &dec.stages {
                for mb in &stg.mem_blocks {
                    Self::exec_taehv_mem_block(
                        &backend, mb, w_base, cur, tmp_past, tmp_cat, tmp_mid, im2col, nxt, b,
                        cur_t, cur_h, cur_w,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }

                // 2x spatial nearest upsample
                let c_cur = stg.tgrow_conv.c_in;
                dk_upsample2x_nearest_nhwc_bf16(
                    cur,
                    tmp_mid,
                    (b * cur_t) as i32,
                    cur_h as i32,
                    cur_w as i32,
                    c_cur as i32,
                    stream,
                );
                cur_h *= 2;
                cur_w *= 2;

                // `TGrow`: 1x1 conv `c_cur -> t_factor * c_cur`. Notice in NHWC `[B, T, H, W, t_factor, c_cur]`,
                // we permute `[H, W, t_factor, c_cur] -> [t_factor, H, W, c_cur]` when `t_factor > 1`!
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &stg.tgrow_conv,
                    w_base,
                    tmp_mid,
                    im2col,
                    nxt,
                    std::ptr::null(),
                    0.0,
                    b * cur_t,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    0,
                    0,
                )?;
                if stg.t_factor > 1 {
                    let tf = stg.t_factor;
                    let elems = b * cur_t * cur_h * cur_w * (tf * c_cur);
                    host_staging.resize(elems, 0);
                    backend.d2h_copy_sync(
                        std::slice::from_raw_parts_mut(
                            (bytemuck::cast_slice_mut::<_, u8>(&mut host_staging[..elems])
                                .as_mut_ptr() as *mut c_void)
                                as *mut u8,
                            elems * 2,
                        ),
                        nxt,
                    )?;
                    backend.sync_compute()?;
                    let mut grown = vec![0u16; elems];
                    let hw = cur_h * cur_w;
                    for bt in 0..(b * cur_t) {
                        for pix in 0..hw {
                            let src_p = &host_staging
                                [(bt * hw + pix) * tf * c_cur..(bt * hw + pix + 1) * tf * c_cur];
                            for sub_t in 0..tf {
                                let dst_bt = bt * tf + sub_t;
                                let dst_p = &mut grown
                                    [(dst_bt * hw + pix) * c_cur..(dst_bt * hw + pix + 1) * c_cur];
                                dst_p.copy_from_slice(&src_p[sub_t * c_cur..(sub_t + 1) * c_cur]);
                            }
                        }
                    }
                    backend.h2d_copy_sync(
                        tmp_mid,
                        std::slice::from_raw_parts(
                            (bytemuck::cast_slice::<_, u8>(&grown).as_ptr() as *const c_void)
                                as *const u8,
                            elems * 2,
                        ),
                    )?;
                    cur_t *= tf;
                } else {
                    dinkster_hal::d2d_copy_async(
                        tmp_mid,
                        nxt,
                        b * cur_t * cur_h * cur_w * c_cur * 2,
                        stream,
                    )?;
                }

                exec_conv2d_nhwc_bf16(
                    &backend,
                    &stg.spatial_conv,
                    w_base,
                    tmp_mid,
                    im2col,
                    cur,
                    std::ptr::null(),
                    0.0,
                    b * cur_t,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    1,
                    1,
                )?;
            }

            for mb in &dec.tail_mem_blocks {
                Self::exec_taehv_mem_block(
                    &backend, mb, w_base, cur, tmp_past, tmp_cat, tmp_mid, im2col, nxt, b, cur_t,
                    cur_h, cur_w,
                )?;
                std::mem::swap(&mut cur, &mut nxt);
            }

            Self::apply_act_gpu_bf16(
                &backend,
                cur,
                tmp_past,
                b * cur_t * cur_h * cur_w * dec.conv_out.c_in,
                dec.act,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &dec.conv_out,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b * cur_t,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;

            let out_elems = b * cur_t * cur_h * cur_w * dec.conv_out.c_out;
            let mut out_u16 = vec![0u16; out_elems];
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut out_u16).as_mut_ptr() as *mut c_void)
                        as *mut u8,
                    out_elems * 2,
                ),
                nxt,
            )?;
            backend.sync_compute()?;
            out_u16
        };

        // Trim leading warmup frames `frames_to_trim = t_upscale_total - 1` (`T_out = T_lat * ratio - (ratio - 1)`),
        // optional `PixelShuffle(P)`, and convert to `[B, 3, T_out, H_px, W_px]` in `[0, 1]`.
        let trim = (dec.t_upscale_total - 1).min(cur_t.saturating_sub(1));
        let t_out = cur_t - trim;
        let p = dec.patch_size;
        let h_px = cur_h * p;
        let w_px = cur_w * p;
        let c_raw = dec.conv_out.c_out;
        let mut vid = vec![0.0f32; b * 3 * t_out * h_px * w_px];

        for bi in 0..b {
            for to in 0..t_out {
                let ti = trim + to;
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let pix = &raw_nhwc[(((bi * cur_t + ti) * cur_h + y) * cur_w + x) * c_raw
                            ..(((bi * cur_t + ti) * cur_h + y) * cur_w + x + 1) * c_raw];
                        for co in 0..3 {
                            for py in 0..p {
                                for px in 0..p {
                                    let ch = (co * p + py) * p + px;
                                    let mut v = bf16::from_bits(pix[ch]).to_f32();
                                    if dec.output_is_pm1 {
                                        v = (v + 1.0) * 0.5;
                                    }
                                    vid[(((bi * 3 + co) * t_out + to) * h_px + (y * p + py))
                                        * w_px
                                        + (x * p + px)] = v.clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
            }
        }

        let _ = &self.enc_2d;
        Ok((vid, vec![b, 3, t_out, h_px, w_px]))
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "tiny_autoencoder_tae",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes.max(self.scratch_cap),
            Vec::new(),
        )
    }
}

impl ParkableStage for TinyAutoEncoderEngine {
    fn stage_name(&self) -> &str {
        "tiny_autoencoder_tae"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(ws) = self.scratch_vmm.take() {
            freed += ws.mapped_bytes();
            self.scratch_cap = 0;
        }
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.weights_vmm.mapped_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}
