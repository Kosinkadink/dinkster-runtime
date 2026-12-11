//! Native Audio & Music Generative Backbones, 1D Oobleck VAEs, and DCAE + HiFi-GAN Vocoders:
//!
//! 1. `AudioOobleckVaeEngine` (`ParkableStage`):
//!    - Auto-detects `Stable Audio Open 1.0` Oobleck VAE (`strides = [2, 4, 4, 8, 8]`, `44.1 kHz`, hop `2048`)
//!      and `ACE-Step 1.5` Oobleck VAE (`strides = [2, 4, 4, 6, 10]`, `48 kHz`, hop `1920`), across both
//!      standalone archives (`.weight_g`/`.weight_v`) and all-in-one bundles (`vae.*` or `pretransform.model.*`
//!      with `.parametrizations.weight.original{0,1}`).
//!    - Runs 100% on GPU via `dk_conv1d_f32`, `dk_conv_transpose1d_f32`, `dk_snake_f32`, and `dk_add_inplace_f32`,
//!      with overlap-add chunked 1D tiled encode/decode for arbitrary-duration stereo waveforms.
//! 2. `MusicDcaeVocoderEngine` (`ParkableStage`):
//!    - Native `ACE-Step v1` `MusicDCAE` (`AutoencoderDC` 2D mel-spectrogram DCAE with `EfficientViTBlock`
//!      multiscale ReLU linear attention + `GLUMBConv` + `ADaMoSHiFiGANV1` `44.1 kHz` stereo vocoder).
//! 3. `StableAudioOpenEngine` (`ParkableStage`):
//!    - `Stable Audio Open 1.0` (`AudioDiffusionTransformer`, `24` blocks, `1536` dim, `24` Q / `12` KV GQA
//!      cross-attention, partial `32`-dim GPT-J split-half RoPE, learned `FourierFeatures` + `NumberConditioner`
//!      for `seconds_start` / `seconds_total`, and `V_PREDICTION_CONTINUOUS` velocity conversion).
//! 4. `AceStepV1Engine` (`ParkableStage`):
//!    - `ACE-Step v1 3.5B` (`ACEStepTransformer2DModel`, `[B, 8, 16, T]`, `PatchEmbed` early convs,
//!      `speaker_embedder`, `genre_embedder`, 6-block Conformer `lyric_encoder`, `24` `LinearTransformerBlock`s
//!      with Sana-style ReLU kernel linear self-attention + interleaved `Qwen2RotaryEmbedding(1e6)` + cross-attn
//!      + 1D `GLUMBConv`, and `T2IFinalLayer`).
//! 5. `AceStepV15Engine` (`ParkableStage`):
//!    - `ACE-Step v1.5` (`2B` `2048`-dim `24`L & `XL` `2560`-dim `32`L, `[B, 64, T]` at `25 Hz`):
//!      `AceStepConditionEncoder` (`text_projector` + 8L `lyric_encoder` + 4L `timbre_encoder`),
//!      `AceStepAudioTokenizer` (`AttentionPooler` + `ResidualFSQ` + `AudioTokenDetokenizer`), and
//!      `AceStepDiTModel` (`Conv1d(192->D, k=2, s=2)`, dual `time_embed` + `time_embed_r`, alternating
//!      `sliding_attention(128)` and `full_attention` GQA layers, and `ConvTranspose1d(D->64, k=2, s=2)`).

use crate::image_backbones_ext::{exec_lite_linear_attn_bf16, exec_rms_adaln_sana_bf16};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_add_inplace_f32, dk_cast_bf16_to_f32, dk_cast_f32_to_bf16,
    dk_conv1d_f32, dk_conv_transpose1d_f32, dk_layer_norm_bf16, dk_masked_biased_sdpa_bf16,
    dk_qk_rms_rope_split_half_bf16, dk_rms_norm_bf16, dk_silu_bf16, dk_silu_f32, dk_snake_f32,
    dk_swiglu_bf16, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{park_vmm_with_mirror, resume_vmm_from_mirror, ParkableStage};
use dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware;
use dinkster_nn::{
    exec_linear, pack_linear, par_copy_bytes, BlobBuilder, BlobSink, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

fn upload_blob_with_mirror(
    backend: &Arc<CudaBackend>,
    host_bytes: &[u8],
) -> Result<(VmmAllocation, Option<(PinnedHostBuffer, usize)>, usize)> {
    let blob_bytes = host_bytes.len().max(4096);
    let mut host = PinnedHostBuffer::alloc_huge_unpinned(blob_bytes)?;
    let _ = host.try_register_cuda();
    if !host_bytes.is_empty() {
        par_copy_bytes(&mut host.as_mut_slice()[..host_bytes.len()], host_bytes);
    }
    let vmm = VmmAllocation::alloc(backend, blob_bytes)?;
    if !host_bytes.is_empty() {
        let chunk_cap = host_bytes.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < host_bytes.len() {
            let take = (host_bytes.len() - off).min(chunk_cap);
            par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &host_bytes[off..off + take],
            );
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok((vmm, Some((host, blob_bytes)), blob_bytes))
}

unsafe fn exec_scale_shift_inplace_bf16(
    x_bf16: *mut c_void,
    scale_bf16: *const c_void,
    shift_bf16: *const c_void,
    tmp_bf16: *mut c_void,
    rows: usize,
    dim: usize,
    stream: *mut c_void,
) {
    dinkster_kernels::dk_copy_2d_strided_bf16(
        x_bf16 as *const c_void,
        0,
        dim as i64,
        tmp_bf16,
        0,
        dim as i64,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_copy_2d_strided_bf16(
        shift_bf16,
        0,
        0,
        x_bf16,
        0,
        dim as i64,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_gated_residual_adaln_bf16(
        x_bf16,
        tmp_bf16 as *const c_void,
        (rows * dim) as i64,
        dim as i64,
        scale_bf16,
        0,
        0,
        std::ptr::null(),
        1,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_add_inplace_bf16(
        x_bf16,
        tmp_bf16 as *const c_void,
        (rows * dim) as i64,
        stream,
    );
}

unsafe fn run_lin_bf16(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base: *const u8,
    inp: *const c_void,
    out: *mut c_void,
    rows: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    exec_linear(
        backend,
        spec,
        base as *const c_void,
        inp,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        out,
        lscratch,
    )
}

// ============================================================================
// Shared Weight-Normalized 1D Conv Helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct WnConv1dSpec {
    w_off: usize,
    b_off: Option<usize>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    groups: usize,
}

fn read_wn_or_plain_f32(st: &SafetensorsFile, pfx: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let plain_k = format!("{pfx}.weight");
    if st.contains(&plain_k) {
        let shape = st.meta(&plain_k)?.shape.clone();
        return Ok((st.read_f32_vec(&plain_k)?, shape));
    }
    let (g_key, v_key) = if st.contains(&format!("{pfx}.weight_g")) {
        (format!("{pfx}.weight_g"), format!("{pfx}.weight_v"))
    } else if st.contains(&format!("{pfx}.parametrizations.weight.original0")) {
        (
            format!("{pfx}.parametrizations.weight.original0"),
            format!("{pfx}.parametrizations.weight.original1"),
        )
    } else {
        bail!("Missing weight or weight_norm parameters for '{pfx}'");
    };
    let shape = st.meta(&v_key)?.shape.clone();
    let g = st.read_f32_vec(&g_key)?;
    let mut v = st.read_f32_vec(&v_key)?;
    let d0 = shape[0];
    if g.len() != d0 || d0 == 0 {
        bail!(
            "Weight-norm dim0 mismatch on '{}': g.len()={} vs shape={:?}",
            pfx,
            g.len(),
            shape
        );
    }
    let slice_len = v.len() / d0;
    for r in 0..d0 {
        let row = &mut v[r * slice_len..(r + 1) * slice_len];
        let mut sq = 0.0f64;
        for &val in row.iter() {
            sq += (val as f64) * (val as f64);
        }
        let scale = (g[r] as f64) / sq.sqrt().max(1e-12);
        for val in row.iter_mut() {
            *val = ((*val as f64) * scale) as f32;
        }
    }
    Ok((v, shape))
}

fn pack_wn_conv1d(
    st: &SafetensorsFile,
    pfx: &str,
    stride: usize,
    pad: usize,
    dilation: usize,
    groups: usize,
    is_transpose: bool,
    sink: &mut impl BlobSink,
) -> Result<WnConv1dSpec> {
    let (w, shape) = read_wn_or_plain_f32(st, pfx)?;
    if shape.len() != 3 {
        bail!("Expected 3D conv1d weight at '{pfx}', got {:?}", shape);
    }
    let (c_in, c_out, k) = if is_transpose {
        (shape[0], shape[1] * groups, shape[2])
    } else {
        (shape[1] * groups, shape[0], shape[2])
    };
    let w_off = sink.push_pod(&w);
    let b_key = format!("{pfx}.bias");
    let b_off = if st.contains(&b_key) {
        Some(sink.push_pod(&st.read_f32_vec(&b_key)?))
    } else {
        None
    };
    Ok(WnConv1dSpec {
        w_off,
        b_off,
        c_in,
        c_out,
        k,
        stride,
        pad,
        dilation,
        groups,
    })
}

#[derive(Debug, Clone, Copy)]
struct OobleckSnakeSpec {
    alpha_off: usize,
    beta_off: usize,
    channels: usize,
}

fn pack_oobleck_snake(
    st: &SafetensorsFile,
    pfx: &str,
    sink: &mut impl BlobSink,
) -> Result<OobleckSnakeSpec> {
    let alpha = st.read_f32_vec(&format!("{pfx}.alpha"))?;
    let beta = st.read_f32_vec(&format!("{pfx}.beta"))?;
    let channels = alpha.len();
    let alpha_off = sink.push_pod(&alpha);
    let beta_off = sink.push_pod(&beta);
    Ok(OobleckSnakeSpec {
        alpha_off,
        beta_off,
        channels,
    })
}

#[derive(Debug, Clone, Copy)]
struct OobleckResUnit {
    act1: OobleckSnakeSpec,
    conv1: WnConv1dSpec,
    act2: OobleckSnakeSpec,
    conv2: WnConv1dSpec,
}

fn pack_oobleck_res_unit(
    st: &SafetensorsFile,
    pfx: &str,
    dilation: usize,
    sink: &mut impl BlobSink,
) -> Result<OobleckResUnit> {
    let pad = (dilation * 6) / 2;
    Ok(OobleckResUnit {
        act1: pack_oobleck_snake(st, &format!("{pfx}.layers.0"), sink)?,
        conv1: pack_wn_conv1d(
            st,
            &format!("{pfx}.layers.1"),
            1,
            pad,
            dilation,
            1,
            false,
            sink,
        )?,
        act2: pack_oobleck_snake(st, &format!("{pfx}.layers.2"), sink)?,
        conv2: pack_wn_conv1d(st, &format!("{pfx}.layers.3"), 1, 0, 1, 1, false, sink)?,
    })
}

#[derive(Debug, Clone, Copy)]
struct OobleckEncBlock {
    res: [OobleckResUnit; 3],
    act: OobleckSnakeSpec,
    down: WnConv1dSpec,
}

#[derive(Debug, Clone, Copy)]
struct OobleckDecBlock {
    act: OobleckSnakeSpec,
    up: WnConv1dSpec,
    res: [OobleckResUnit; 3],
}

// ============================================================================
// 1. AudioOobleckVaeEngine (`Stable Audio Open 1.0` & `ACE-Step 1.5` 1D VAE)
// ============================================================================

pub struct AudioOobleckVaeEngine {
    backend: Arc<CudaBackend>,
    name: String,
    pub sample_rate: usize,
    pub latent_dim: usize,
    pub audio_channels: usize,
    pub strides: Vec<usize>,
    pub hop_length: usize,
    enc_in: Option<WnConv1dSpec>,
    enc_blocks: Vec<OobleckEncBlock>,
    enc_act_out: Option<OobleckSnakeSpec>,
    enc_out: Option<WnConv1dSpec>,
    dec_in: WnConv1dSpec,
    dec_blocks: Vec<OobleckDecBlock>,
    dec_act_out: OobleckSnakeSpec,
    dec_out: WnConv1dSpec,
    weights_vmm: VmmAllocation,
    host_mirror: Option<(PinnedHostBuffer, usize)>,
    pub blob_bytes: usize,
}

impl AudioOobleckVaeEngine {
    pub fn detect_prefix(st: &SafetensorsFile) -> Option<String> {
        for pfx in ["", "vae.", "pretransform.model."] {
            let k_g = format!("{pfx}decoder.layers.0.weight_g");
            let k_p = format!("{pfx}decoder.layers.0.parametrizations.weight.original0");
            let k_w = format!("{pfx}decoder.layers.0.weight");
            if (st.contains(&k_g) || st.contains(&k_p) || st.contains(&k_w))
                && (st.contains(&format!("{pfx}decoder.layers.1.layers.0.alpha"))
                    || st.contains(&format!("{pfx}decoder.layers.2.layers.0.alpha")))
            {
                return Some(pfx.to_string());
            }
        }
        None
    }

    pub fn load(backend: Arc<CudaBackend>, path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(path.as_ref())?;
        Self::load_from_archive(backend, &st)
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = Self::detect_prefix(st).with_context(|| {
            format!(
                "Archive {} does not contain AudioOobleckVAE weights",
                st.path().display()
            )
        })?;

        let mut dec_strides_rev = Vec::new();
        let mut bi = 1usize;
        loop {
            let up_pfx = format!("{pfx}decoder.layers.{bi}.layers.1");
            let v_key = if st.contains(&format!("{up_pfx}.weight_v")) {
                Some(format!("{up_pfx}.weight_v"))
            } else if st.contains(&format!("{up_pfx}.parametrizations.weight.original1")) {
                Some(format!("{up_pfx}.parametrizations.weight.original1"))
            } else if st.contains(&format!("{up_pfx}.weight")) {
                Some(format!("{up_pfx}.weight"))
            } else {
                None
            };
            let Some(vk) = v_key else { break };
            let k_len = *st.meta(&vk)?.shape.last().unwrap_or(&0);
            if k_len < 2 {
                break;
            }
            dec_strides_rev.push(k_len / 2);
            bi += 1;
        }
        if dec_strides_rev.is_empty() {
            bail!("Failed to detect AudioOobleckVAE decoder blocks");
        }
        let num_stages = dec_strides_rev.len();
        let mut strides = dec_strides_rev.clone();
        strides.reverse();
        let hop_length: usize = strides.iter().copied().product();
        let sample_rate = if hop_length == 1920 { 48_000 } else { 44_100 };

        let mut blob = BlobBuilder::with_capacity(256 << 20);

        let dec_in = pack_wn_conv1d(
            st,
            &format!("{pfx}decoder.layers.0"),
            1,
            3,
            1,
            1,
            false,
            &mut blob,
        )?;
        let latent_dim = dec_in.c_in;
        let mut dec_blocks = Vec::with_capacity(num_stages);
        for (idx, &s) in dec_strides_rev.iter().enumerate() {
            let bpfx = format!("{pfx}decoder.layers.{}", idx + 1);
            let pad = (s + 1) / 2;
            dec_blocks.push(OobleckDecBlock {
                act: pack_oobleck_snake(st, &format!("{bpfx}.layers.0"), &mut blob)?,
                up: pack_wn_conv1d(
                    st,
                    &format!("{bpfx}.layers.1"),
                    s,
                    pad,
                    1,
                    1,
                    true,
                    &mut blob,
                )?,
                res: [
                    pack_oobleck_res_unit(st, &format!("{bpfx}.layers.2"), 1, &mut blob)?,
                    pack_oobleck_res_unit(st, &format!("{bpfx}.layers.3"), 3, &mut blob)?,
                    pack_oobleck_res_unit(st, &format!("{bpfx}.layers.4"), 9, &mut blob)?,
                ],
            });
        }
        let dec_tail_act_idx = num_stages + 1;
        let dec_tail_conv_idx = num_stages + 2;
        let dec_act_out = pack_oobleck_snake(
            st,
            &format!("{pfx}decoder.layers.{dec_tail_act_idx}"),
            &mut blob,
        )?;
        let dec_out = pack_wn_conv1d(
            st,
            &format!("{pfx}decoder.layers.{dec_tail_conv_idx}"),
            1,
            3,
            1,
            1,
            false,
            &mut blob,
        )?;
        let audio_channels = dec_out.c_out;

        let has_enc = st.contains(&format!("{pfx}encoder.layers.0.weight_g"))
            || st.contains(&format!(
                "{pfx}encoder.layers.0.parametrizations.weight.original0"
            ))
            || st.contains(&format!("{pfx}encoder.layers.0.weight"));
        let (enc_in, enc_blocks, enc_act_out, enc_out) = if has_enc {
            let e_in = pack_wn_conv1d(
                st,
                &format!("{pfx}encoder.layers.0"),
                1,
                3,
                1,
                1,
                false,
                &mut blob,
            )?;
            let mut e_blocks = Vec::with_capacity(num_stages);
            for (idx, &s) in strides.iter().enumerate() {
                let bpfx = format!("{pfx}encoder.layers.{}", idx + 1);
                let pad = (s + 1) / 2;
                e_blocks.push(OobleckEncBlock {
                    res: [
                        pack_oobleck_res_unit(st, &format!("{bpfx}.layers.0"), 1, &mut blob)?,
                        pack_oobleck_res_unit(st, &format!("{bpfx}.layers.1"), 3, &mut blob)?,
                        pack_oobleck_res_unit(st, &format!("{bpfx}.layers.2"), 9, &mut blob)?,
                    ],
                    act: pack_oobleck_snake(st, &format!("{bpfx}.layers.3"), &mut blob)?,
                    down: pack_wn_conv1d(
                        st,
                        &format!("{bpfx}.layers.4"),
                        s,
                        pad,
                        1,
                        1,
                        false,
                        &mut blob,
                    )?,
                });
            }
            let e_act = pack_oobleck_snake(
                st,
                &format!("{pfx}encoder.layers.{}", num_stages + 1),
                &mut blob,
            )?;
            let e_out = pack_wn_conv1d(
                st,
                &format!("{pfx}encoder.layers.{}", num_stages + 2),
                1,
                1,
                1,
                1,
                false,
                &mut blob,
            )?;
            (Some(e_in), e_blocks, Some(e_act), Some(e_out))
        } else {
            (None, Vec::new(), None, None)
        };

        let host_bytes = blob.finish_vec();
        let (vmm, host_mirror, blob_bytes) = upload_blob_with_mirror(&backend, &host_bytes)?;

        let variant = if hop_length == 1920 {
            "ace_1_5_oobleck_vae"
        } else {
            "stable_audio_oobleck_vae"
        };

        Ok(Self {
            backend,
            name: variant.to_string(),
            sample_rate,
            latent_dim,
            audio_channels,
            strides,
            hop_length,
            enc_in,
            enc_blocks,
            enc_act_out,
            enc_out,
            dec_in,
            dec_blocks,
            dec_act_out,
            dec_out,
            weights_vmm: vmm,
            host_mirror,
            blob_bytes,
        })
    }

    fn ensure_resident(&mut self) -> Result<usize> {
        if self.weights_vmm.is_unmapped() {
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)?;
        }
        Ok(self.weights_vmm.as_ptr() as usize)
    }

    unsafe fn run_conv1d(
        x: *const f32,
        out: *mut f32,
        spec: &WnConv1dSpec,
        w_base: *const u8,
        b: usize,
        l_in: usize,
        stream: *mut c_void,
    ) -> usize {
        let eff_k = spec.dilation * (spec.k - 1) + 1;
        let l_out = (l_in + 2 * spec.pad - eff_k) / spec.stride + 1;
        let b_ptr = spec
            .b_off
            .map(|o| w_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_conv1d_f32(
            x,
            w_base.add(spec.w_off) as *const f32,
            b_ptr,
            out,
            b as i32,
            spec.c_in as i32,
            l_in as i32,
            spec.c_out as i32,
            l_out as i32,
            spec.k as i32,
            spec.stride as i32,
            spec.pad as i32,
            spec.dilation as i32,
            spec.groups as i32,
            0,
            stream,
        );
        l_out
    }

    unsafe fn run_conv_transpose1d(
        x: *const f32,
        out: *mut f32,
        spec: &WnConv1dSpec,
        w_base: *const u8,
        b: usize,
        l_in: usize,
        stream: *mut c_void,
    ) -> usize {
        let l_out = (l_in - 1) * spec.stride + spec.k - 2 * spec.pad;
        let b_ptr = spec
            .b_off
            .map(|o| w_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_conv_transpose1d_f32(
            x,
            w_base.add(spec.w_off) as *const f32,
            b_ptr,
            out,
            b as i32,
            spec.c_in as i32,
            l_in as i32,
            spec.c_out as i32,
            l_out as i32,
            spec.k as i32,
            spec.stride as i32,
            spec.pad as i32,
            spec.groups as i32,
            1.0,
            stream,
        );
        l_out
    }

    unsafe fn run_snake(
        x: *const f32,
        out: *mut f32,
        spec: &OobleckSnakeSpec,
        w_base: *const u8,
        b: usize,
        l: usize,
        stream: *mut c_void,
    ) {
        dk_snake_f32(
            x,
            w_base.add(spec.alpha_off) as *const f32,
            w_base.add(spec.beta_off) as *const f32,
            out,
            b as i32,
            spec.channels as i32,
            l as i32,
            1,
            stream,
        );
    }

    unsafe fn run_res_unit(
        x: *mut f32,
        tmp_a: *mut f32,
        tmp_b: *mut f32,
        ru: &OobleckResUnit,
        w_base: *const u8,
        b: usize,
        l: usize,
        stream: *mut c_void,
    ) {
        Self::run_snake(x, tmp_a, &ru.act1, w_base, b, l, stream);
        Self::run_conv1d(tmp_a, tmp_b, &ru.conv1, w_base, b, l, stream);
        Self::run_snake(tmp_b, tmp_a, &ru.act2, w_base, b, l, stream);
        Self::run_conv1d(tmp_a, tmp_b, &ru.conv2, w_base, b, l, stream);
        dk_add_inplace_f32(x, tmp_b, (b * ru.conv2.c_out * l) as i64, stream);
    }

    /// Decodes `[B, 64, T_lat]` audio latents into stereo waveform `[B, 2, T_lat * hop_length]`.
    pub fn decode_latent_f32(
        &mut self,
        latent: &[f32],
        b: usize,
        c_lat: usize,
        t_lat: usize,
    ) -> Result<(Vec<f32>, [usize; 3])> {
        if c_lat != self.latent_dim {
            bail!(
                "{} expected latent_dim={}, got {}",
                self.name,
                self.latent_dim,
                c_lat
            );
        }
        if latent.len() != b * c_lat * t_lat {
            bail!(
                "{} decode buffer len {} != {}*{}*{}",
                self.name,
                latent.len(),
                b,
                c_lat,
                t_lat
            );
        }
        // Overlap-add 1D tiling when output samples exceed ~524k samples per batch item.
        let max_chunk_lat = 256usize;
        let overlap_lat = 32usize;
        if t_lat > max_chunk_lat + overlap_lat {
            return self.decode_latent_tiled_f32(
                latent,
                b,
                c_lat,
                t_lat,
                max_chunk_lat,
                overlap_lat,
            );
        }

        let w_base = self.ensure_resident()? as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;

        // Compute max intermediate [B, C, L] capacity across stages:
        let mut max_elems = b * c_lat * t_lat;
        let mut cur_l = t_lat;
        max_elems = max_elems.max(b * self.dec_in.c_out * cur_l);
        for blk in &self.dec_blocks {
            cur_l *= blk.up.stride;
            max_elems = max_elems.max(b * blk.up.c_in * cur_l);
            max_elems = max_elems.max(b * blk.up.c_out * cur_l);
        }
        let buf_bytes = (max_elems * 4).max(256);
        let buf_x = VmmAllocation::alloc(&self.backend, buf_bytes)?;
        let buf_a = VmmAllocation::alloc(&self.backend, buf_bytes)?;
        let buf_b = VmmAllocation::alloc(&self.backend, buf_bytes)?;

        unsafe {
            self.backend.h2d_copy_sync(
                (buf_a.as_ptr() as usize) as *mut c_void,
                bytemuck::cast_slice(latent),
            )
        }?;

        let mut l = t_lat;
        unsafe {
            let x_ptr = buf_x.as_ptr() as usize as *mut f32;
            let a_ptr = buf_a.as_ptr() as usize as *mut f32;
            let b_ptr = buf_b.as_ptr() as usize as *mut f32;

            l = Self::run_conv1d(a_ptr, x_ptr, &self.dec_in, w_base, b, l, stream);
            for blk in &self.dec_blocks {
                Self::run_snake(x_ptr, a_ptr, &blk.act, w_base, b, l, stream);
                l = Self::run_conv_transpose1d(a_ptr, x_ptr, &blk.up, w_base, b, l, stream);
                for ru in &blk.res {
                    Self::run_res_unit(x_ptr, a_ptr, b_ptr, ru, w_base, b, l, stream);
                }
            }
            Self::run_snake(x_ptr, a_ptr, &self.dec_act_out, w_base, b, l, stream);
            l = Self::run_conv1d(a_ptr, x_ptr, &self.dec_out, w_base, b, l, stream);
        }

        let out_elems = b * self.audio_channels * l;
        let mut out = vec![0.0f32; out_elems];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut out),
                (buf_x.as_ptr() as usize) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        Ok((out, [b, self.audio_channels, l]))
    }

    pub fn decode_latent_tiled_f32(
        &mut self,
        latent: &[f32],
        b: usize,
        c_lat: usize,
        t_lat: usize,
        tile_lat: usize,
        overlap_lat: usize,
    ) -> Result<(Vec<f32>, [usize; 3])> {
        let step = tile_lat.saturating_sub(overlap_lat).max(1);
        let total_samples = t_lat * self.hop_length;
        let ch = self.audio_channels;
        let mut acc = vec![0.0f32; b * ch * total_samples];
        let mut wsum = vec![0.0f32; total_samples];

        let mut pos = 0usize;
        while pos < t_lat {
            let end = (pos + tile_lat).min(t_lat);
            let cur_t = end - pos;
            let mut chunk = vec![0.0f32; b * c_lat * cur_t];
            for bi in 0..b {
                for ci in 0..c_lat {
                    let src_off = (bi * c_lat + ci) * t_lat + pos;
                    let dst_off = (bi * c_lat + ci) * cur_t;
                    chunk[dst_off..dst_off + cur_t]
                        .copy_from_slice(&latent[src_off..src_off + cur_t]);
                }
            }
            let (wav_chunk, [_, _, chunk_samples]) =
                self.decode_latent_f32(&chunk, b, c_lat, cur_t)?;
            let wav_start = pos * self.hop_length;
            let fade_samples = overlap_lat * self.hop_length;
            for s in 0..chunk_samples {
                if wav_start + s >= total_samples {
                    break;
                }
                let mut wt = 1.0f32;
                if pos > 0 && fade_samples > 0 && s < fade_samples {
                    wt *= (s as f32 + 0.5) / (fade_samples as f32);
                }
                if end < t_lat && fade_samples > 0 && s + fade_samples >= chunk_samples {
                    let rem = chunk_samples - 1 - s;
                    wt *= (rem as f32 + 0.5) / (fade_samples as f32);
                }
                wsum[wav_start + s] += wt;
                for bi in 0..b {
                    for ci in 0..ch {
                        acc[(bi * ch + ci) * total_samples + wav_start + s] +=
                            wav_chunk[(bi * ch + ci) * chunk_samples + s] * wt;
                    }
                }
            }
            if end == t_lat {
                break;
            }
            pos += step;
        }
        for bi in 0..b {
            for ci in 0..ch {
                let row =
                    &mut acc[(bi * ch + ci) * total_samples..(bi * ch + ci + 1) * total_samples];
                for (v, &w) in row.iter_mut().zip(wsum.iter()) {
                    if w > 1e-8 {
                        *v /= w;
                    }
                }
            }
        }
        Ok((acc, [b, ch, total_samples]))
    }

    /// Encodes `[B, 2, T_samples]` stereo waveform into deterministic posterior `mean` `[B, 64, T_lat]`.
    pub fn encode_audio_f32(
        &mut self,
        waveform: &[f32],
        b: usize,
        channels: usize,
        samples: usize,
    ) -> Result<(Vec<f32>, [usize; 3])> {
        let Some(enc_in) = self.enc_in else {
            bail!(
                "{} archive does not contain Oobleck encoder weights",
                self.name
            );
        };
        let enc_act_out = self.enc_act_out.unwrap();
        let enc_out = self.enc_out.unwrap();

        let mono_expanded;
        let wav_ref: &[f32] = if channels == 1 && self.audio_channels == 2 {
            let mut tmp = vec![0.0f32; b * 2 * samples];
            for bi in 0..b {
                let src = &waveform[bi * samples..(bi + 1) * samples];
                tmp[(bi * 2) * samples..(bi * 2 + 1) * samples].copy_from_slice(src);
                tmp[(bi * 2 + 1) * samples..(bi * 2 + 2) * samples].copy_from_slice(src);
            }
            mono_expanded = tmp;
            &mono_expanded
        } else if channels == self.audio_channels {
            waveform
        } else {
            bail!(
                "{} expected {} audio channels, got {}",
                self.name,
                self.audio_channels,
                channels
            );
        };

        let padded_samples = ((samples + self.hop_length - 1) / self.hop_length) * self.hop_length;
        let mut padded_storage = Vec::new();
        let in_slice: &[f32] = if padded_samples != samples {
            padded_storage.resize(b * self.audio_channels * padded_samples, 0.0);
            for bc in 0..(b * self.audio_channels) {
                padded_storage[bc * padded_samples..bc * padded_samples + samples]
                    .copy_from_slice(&wav_ref[bc * samples..(bc + 1) * samples]);
            }
            &padded_storage
        } else {
            wav_ref
        };

        let w_base = self.ensure_resident()? as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;

        let mut max_elems = b * self.audio_channels * padded_samples;
        let mut cur_l = padded_samples;
        max_elems = max_elems.max(b * enc_in.c_out * cur_l);
        for blk in &self.enc_blocks {
            let next_l = cur_l / blk.down.stride + 4;
            max_elems = max_elems.max(b * blk.down.c_out * next_l);
            cur_l = next_l;
        }
        let buf_bytes = (max_elems * 4).max(256);
        let buf_x = VmmAllocation::alloc(&self.backend, buf_bytes)?;
        let buf_a = VmmAllocation::alloc(&self.backend, buf_bytes)?;
        let buf_b = VmmAllocation::alloc(&self.backend, buf_bytes)?;

        unsafe {
            self.backend.h2d_copy_sync(
                (buf_a.as_ptr() as usize) as *mut c_void,
                bytemuck::cast_slice(in_slice),
            )
        }?;

        let enc_blocks = self.enc_blocks.clone();
        let mut l = padded_samples;
        unsafe {
            let x_ptr = buf_x.as_ptr() as usize as *mut f32;
            let a_ptr = buf_a.as_ptr() as usize as *mut f32;
            let b_ptr = buf_b.as_ptr() as usize as *mut f32;

            l = Self::run_conv1d(a_ptr, x_ptr, &enc_in, w_base, b, l, stream);
            for blk in &enc_blocks {
                for ru in &blk.res {
                    Self::run_res_unit(x_ptr, a_ptr, b_ptr, ru, w_base, b, l, stream);
                }
                Self::run_snake(x_ptr, a_ptr, &blk.act, w_base, b, l, stream);
                l = Self::run_conv1d(a_ptr, x_ptr, &blk.down, w_base, b, l, stream);
            }
            Self::run_snake(x_ptr, a_ptr, &enc_act_out, w_base, b, l, stream);
            l = Self::run_conv1d(a_ptr, x_ptr, &enc_out, w_base, b, l, stream);
        }

        let raw_elems = b * enc_out.c_out * l;
        let mut raw_stats = vec![0.0f32; raw_elems];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut raw_stats),
                (buf_x.as_ptr() as usize) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // First half along channel dim is `mean` (`[B, 64, L]` from `[B, 128, L]`).
        let target_l = padded_samples / self.hop_length;
        let out_l = l.min(target_l);
        let mut mean = vec![0.0f32; b * self.latent_dim * out_l];
        for bi in 0..b {
            for ci in 0..self.latent_dim {
                let src_off = (bi * enc_out.c_out + ci) * l;
                let dst_off = (bi * self.latent_dim + ci) * out_l;
                mean[dst_off..dst_off + out_l]
                    .copy_from_slice(&raw_stats[src_off..src_off + out_l]);
            }
        }
        Ok((mean, [b, self.latent_dim, out_l]))
    }
}

impl ParkableStage for AudioOobleckVaeEngine {
    fn stage_name(&self) -> &str {
        &self.name
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        park_vmm_with_mirror(&self.backend, &mut self.weights_vmm, &mut self.host_mirror)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)
    }
}

// ============================================================================
// 2. MusicDcaeVocoderEngine (`ACE-Step v1` `MusicDCAE` + `ADaMoSHiFiGANV1`)
// ============================================================================

#[derive(Clone)]
struct DcaeConv2dHost {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    groups: usize,
}

impl DcaeConv2dHost {
    fn load(
        st: &SafetensorsFile,
        pfx: &str,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        groups: usize,
    ) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let sh_vec = &st.meta(&wk)?.shape;
        let c_out = sh_vec[0];
        let c_in = sh_vec[1] * groups;
        let (kh, kw) = (sh_vec[2], sh_vec[3]);
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            Some(st.read_f32_vec(&bk)?)
        } else {
            None
        };
        Ok(Self {
            w,
            b,
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            groups,
        })
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h + 2 * self.ph - self.kh) / self.sh + 1;
        let ow = (w + 2 * self.pw - self.kw) / self.sw + 1;
        let mut out = vec![0.0f32; b * self.c_out * oh * ow];
        let cin_g = self.c_in / self.groups;
        let cout_g = self.c_out / self.groups;
        for bi in 0..b {
            for g in 0..self.groups {
                for co in 0..cout_g {
                    let oc = g * cout_g + co;
                    let bias_v = self.b.as_ref().map(|bv| bv[oc]).unwrap_or(0.0);
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = bias_v;
                            for ci in 0..cin_g {
                                let ic = g * cin_g + ci;
                                for ky in 0..self.kh {
                                    let iy = (oy * self.sh + ky) as isize - self.ph as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for kx in 0..self.kw {
                                        let ix = (ox * self.sw + kx) as isize - self.pw as isize;
                                        if ix < 0 || ix >= w as isize {
                                            continue;
                                        }
                                        let xv = x[((bi * self.c_in + ic) * h + iy as usize) * w
                                            + ix as usize];
                                        let wv = self.w
                                            [((oc * cin_g + ci) * self.kh + ky) * self.kw + kx];
                                        acc += xv * wv;
                                    }
                                }
                            }
                            out[((bi * self.c_out + oc) * oh + oy) * ow + ox] = acc;
                        }
                    }
                }
            }
        }
        (out, oh, ow)
    }
}

#[derive(Clone)]
struct DcaeRmsNormBias {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    eps: f32,
}

impl DcaeRmsNormBias {
    fn load(st: &SafetensorsFile, pfx: &str, eps: f32) -> Result<Self> {
        let w = st.read_f32_vec(&format!("{pfx}.weight"))?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            Some(st.read_f32_vec(&bk)?)
        } else {
            None
        };
        Ok(Self { w, b, eps })
    }

    fn apply_nchw(&self, x: &mut [f32], b: usize, c: usize, hw: usize) {
        for bi in 0..b {
            for p in 0..hw {
                let mut sq = 0.0f32;
                for ci in 0..c {
                    let v = x[(bi * c + ci) * hw + p];
                    sq += v * v;
                }
                let inv = 1.0f32 / (sq / (c as f32) + self.eps).sqrt();
                for ci in 0..c {
                    let idx = (bi * c + ci) * hw + p;
                    let bias_v = self.b.as_ref().map(|bv| bv[ci]).unwrap_or(0.0);
                    x[idx] = x[idx] * inv * self.w[ci] + bias_v;
                }
            }
        }
    }
}

#[derive(Clone)]
enum DcaeStageItem {
    Res {
        conv1: DcaeConv2dHost,
        conv2: DcaeConv2dHost,
        norm: DcaeRmsNormBias,
    },
    EffVit {
        to_q: Vec<f32>,
        to_k: Vec<f32>,
        to_v: Vec<f32>,
        ms_in: Vec<DcaeConv2dHost>,
        ms_out: Vec<DcaeConv2dHost>,
        to_out: Vec<f32>,
        attn_norm: DcaeRmsNormBias,
        head_dim: usize,
        glu_inv: DcaeConv2dHost,
        glu_dep: DcaeConv2dHost,
        glu_pnt: DcaeConv2dHost,
        glu_norm: DcaeRmsNormBias,
    },
    Up {
        conv: DcaeConv2dHost,
        in_ch: usize,
        out_ch: usize,
        interpolate: bool,
    },
    Down {
        conv: DcaeConv2dHost,
        in_ch: usize,
        out_ch: usize,
    },
}

#[derive(Clone, Copy)]
struct VocoderConvNeXtBlock {
    dw: WnConv1dSpec,
    ln_w_off: usize,
    ln_b_off: usize,
    pw1_w_off: usize,
    pw1_b_off: usize,
    pw2_w_off: usize,
    pw2_b_off: usize,
    gamma_off: Option<usize>,
    dim: usize,
    mlp_dim: usize,
}

#[derive(Clone, Copy)]
struct VocoderResBlock1 {
    convs1: [WnConv1dSpec; 3],
    convs2: [WnConv1dSpec; 3],
}

pub struct MusicDcaeVocoderEngine {
    backend: Arc<CudaBackend>,
    pub sample_rate: usize,
    pub scale_factor: f32,
    pub shift_factor: f32,
    dec_conv_in: DcaeConv2dHost,
    dec_stages: Vec<Vec<DcaeStageItem>>,
    dec_norm_out: DcaeRmsNormBias,
    dec_conv_out: DcaeConv2dHost,
    enc_conv_in: Option<DcaeConv2dHost>,
    enc_stages: Vec<Vec<DcaeStageItem>>,
    enc_conv_out: Option<DcaeConv2dHost>,
    bb_stem_conv: WnConv1dSpec,
    bb_stem_ln_w: usize,
    bb_stem_ln_b: usize,
    bb_mid_lns: Vec<(usize, usize, WnConv1dSpec)>,
    bb_stages: Vec<Vec<VocoderConvNeXtBlock>>,
    bb_norm_w: usize,
    bb_norm_b: usize,
    hifi_pre: WnConv1dSpec,
    hifi_ups: Vec<WnConv1dSpec>,
    hifi_resblocks: Vec<VocoderResBlock1>,
    hifi_num_kernels: usize,
    hifi_post: WnConv1dSpec,
    weights_vmm: VmmAllocation,
    host_mirror: Option<(PinnedHostBuffer, usize)>,
    pub blob_bytes: usize,
}

fn wn_or_plain_weight_key(st: &SafetensorsFile, pfx: &str) -> Option<String> {
    for suffix in ["weight", "weight_v", "parametrizations.weight.original1"] {
        let k = format!("{pfx}.{suffix}");
        if st.contains(&k) {
            return Some(k);
        }
    }
    None
}

impl MusicDcaeVocoderEngine {
    pub fn is_music_dcae_archive(st: &SafetensorsFile) -> bool {
        (st.contains("vae.dcae.decoder.conv_in.weight")
            || st.contains("dcae.decoder.conv_in.weight"))
            && (wn_or_plain_weight_key(st, "vae.vocoder.head.conv_post").is_some()
                || wn_or_plain_weight_key(st, "vocoder.head.conv_post").is_some())
    }

    fn load_dcae_block(st: &SafetensorsFile, pfx: &str, ch: usize) -> Result<DcaeStageItem> {
        if st.contains(&format!("{pfx}.conv1.weight")) {
            Ok(DcaeStageItem::Res {
                conv1: DcaeConv2dHost::load(st, &format!("{pfx}.conv1"), 1, 1, 1, 1, 1)?,
                conv2: DcaeConv2dHost::load(st, &format!("{pfx}.conv2"), 1, 1, 1, 1, 1)?,
                norm: DcaeRmsNormBias::load(st, &format!("{pfx}.norm"), 1e-5)?,
            })
        } else {
            let head_dim = 32usize;
            let heads = ch / head_dim;
            let mut ms_in = Vec::new();
            let mut ms_out = Vec::new();
            let mut mi = 0usize;
            while st.contains(&format!("{pfx}.attn.to_qkv_multiscale.{mi}.proj_in.weight")) {
                let k_sh = &st
                    .meta(&format!("{pfx}.attn.to_qkv_multiscale.{mi}.proj_in.weight"))?
                    .shape;
                let ks = k_sh[2];
                ms_in.push(DcaeConv2dHost::load(
                    st,
                    &format!("{pfx}.attn.to_qkv_multiscale.{mi}.proj_in"),
                    1,
                    1,
                    ks / 2,
                    ks / 2,
                    3 * ch,
                )?);
                ms_out.push(DcaeConv2dHost::load(
                    st,
                    &format!("{pfx}.attn.to_qkv_multiscale.{mi}.proj_out"),
                    1,
                    1,
                    0,
                    0,
                    3 * heads,
                )?);
                mi += 1;
            }
            Ok(DcaeStageItem::EffVit {
                to_q: st.read_f32_vec(&format!("{pfx}.attn.to_q.weight"))?,
                to_k: st.read_f32_vec(&format!("{pfx}.attn.to_k.weight"))?,
                to_v: st.read_f32_vec(&format!("{pfx}.attn.to_v.weight"))?,
                ms_in,
                ms_out,
                to_out: st.read_f32_vec(&format!("{pfx}.attn.to_out.weight"))?,
                attn_norm: DcaeRmsNormBias::load(st, &format!("{pfx}.attn.norm_out"), 1e-5)?,
                head_dim,
                glu_inv: DcaeConv2dHost::load(
                    st,
                    &format!("{pfx}.conv_out.conv_inverted"),
                    1,
                    1,
                    0,
                    0,
                    1,
                )?,
                glu_dep: DcaeConv2dHost::load(
                    st,
                    &format!("{pfx}.conv_out.conv_depth"),
                    1,
                    1,
                    1,
                    1,
                    ch * 8,
                )?,
                glu_pnt: DcaeConv2dHost::load(
                    st,
                    &format!("{pfx}.conv_out.conv_point"),
                    1,
                    1,
                    0,
                    0,
                    1,
                )?,
                glu_norm: DcaeRmsNormBias::load(st, &format!("{pfx}.conv_out.norm"), 1e-5)?,
            })
        }
    }

    pub fn load(backend: Arc<CudaBackend>, path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(path.as_ref())?;
        Self::load_from_archive(backend, &st)
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let dpfx = if st.contains("vae.dcae.decoder.conv_in.weight") {
            "vae.dcae."
        } else {
            "dcae."
        };
        let vpfx = if wn_or_plain_weight_key(st, "vae.vocoder.head.conv_pre").is_some() {
            "vae.vocoder."
        } else {
            "vocoder."
        };

        let dec_conv_in =
            DcaeConv2dHost::load(st, &format!("{dpfx}decoder.conv_in"), 1, 1, 1, 1, 1)?;
        let mut num_up_stages = 0usize;
        while st.contains(&format!(
            "{dpfx}decoder.up_blocks.{num_up_stages}.0.conv1.weight"
        )) || st.contains(&format!(
            "{dpfx}decoder.up_blocks.{num_up_stages}.0.conv.weight"
        )) || st.contains(&format!(
            "{dpfx}decoder.up_blocks.{num_up_stages}.0.attn.to_q.weight"
        )) {
            num_up_stages += 1;
        }
        // Note: AutoencoderDC Decoder runs `for up_block in reversed(self.up_blocks):`
        let mut dec_stages = Vec::with_capacity(num_up_stages);
        for si in (0..num_up_stages).rev() {
            let mut stage_items = Vec::new();
            let mut li = 0usize;
            loop {
                let ipfx = format!("{dpfx}decoder.up_blocks.{si}.{li}");
                if st.contains(&format!("{ipfx}.conv.weight")) {
                    let c = DcaeConv2dHost::load(st, &format!("{ipfx}.conv"), 1, 1, 1, 1, 1)?;
                    let in_ch = c.c_in;
                    // When interpolate=True, conv out_channels == target out_ch; when pixel_shuffle, conv out_channels == 4 * out_ch.
                    let next_k = format!("{dpfx}decoder.up_blocks.{si}.{}.conv1.weight", li + 1);
                    let next_ak =
                        format!("{dpfx}decoder.up_blocks.{si}.{}.attn.to_q.weight", li + 1);
                    let target_out = if st.contains(&next_k) {
                        st.meta(&next_k)?.shape[0]
                    } else if st.contains(&next_ak) {
                        st.meta(&next_ak)?.shape[1]
                    } else {
                        c.c_out
                    };
                    let interpolate = c.c_out == target_out;
                    stage_items.push(DcaeStageItem::Up {
                        conv: c,
                        in_ch,
                        out_ch: target_out,
                        interpolate,
                    });
                } else if st.contains(&format!("{ipfx}.conv1.weight")) {
                    let ch = st.meta(&format!("{ipfx}.conv1.weight"))?.shape[0];
                    stage_items.push(Self::load_dcae_block(st, &ipfx, ch)?);
                } else if st.contains(&format!("{ipfx}.attn.to_q.weight")) {
                    let ch = st.meta(&format!("{ipfx}.attn.to_q.weight"))?.shape[1];
                    stage_items.push(Self::load_dcae_block(st, &ipfx, ch)?);
                } else {
                    break;
                }
                li += 1;
            }
            dec_stages.push(stage_items);
        }
        let dec_norm_out = DcaeRmsNormBias::load(st, &format!("{dpfx}decoder.norm_out"), 1e-5)?;
        let dec_conv_out =
            DcaeConv2dHost::load(st, &format!("{dpfx}decoder.conv_out"), 1, 1, 1, 1, 1)?;

        let (enc_conv_in, enc_stages, enc_conv_out) = if st
            .contains(&format!("{dpfx}encoder.conv_in.weight"))
        {
            let e_in = DcaeConv2dHost::load(st, &format!("{dpfx}encoder.conv_in"), 1, 1, 1, 1, 1)?;
            let mut e_stages = Vec::new();
            let mut si = 0usize;
            loop {
                let spfx = format!("{dpfx}encoder.down_blocks.{si}");
                if !st.contains(&format!("{spfx}.0.conv1.weight"))
                    && !st.contains(&format!("{spfx}.0.attn.to_q.weight"))
                {
                    break;
                }
                let mut items = Vec::new();
                let mut li = 0usize;
                loop {
                    let ipfx = format!("{spfx}.{li}");
                    if st.contains(&format!("{ipfx}.conv.weight")) {
                        let c = DcaeConv2dHost::load(st, &format!("{ipfx}.conv"), 2, 2, 1, 1, 1)?;
                        let (in_ch, out_ch) = (c.c_in, c.c_out);
                        items.push(DcaeStageItem::Down {
                            conv: c,
                            in_ch,
                            out_ch,
                        });
                    } else if st.contains(&format!("{ipfx}.conv1.weight")) {
                        let ch = st.meta(&format!("{ipfx}.conv1.weight"))?.shape[0];
                        items.push(Self::load_dcae_block(st, &ipfx, ch)?);
                    } else if st.contains(&format!("{ipfx}.attn.to_q.weight")) {
                        let ch = st.meta(&format!("{ipfx}.attn.to_q.weight"))?.shape[1];
                        items.push(Self::load_dcae_block(st, &ipfx, ch)?);
                    } else {
                        break;
                    }
                    li += 1;
                }
                e_stages.push(items);
                si += 1;
            }
            let e_out =
                DcaeConv2dHost::load(st, &format!("{dpfx}encoder.conv_out"), 1, 1, 1, 1, 1)?;
            (Some(e_in), e_stages, Some(e_out))
        } else {
            (None, Vec::new(), None)
        };

        // Pack `ADaMoSHiFiGANV1` 1D vocoder onto GPU VMM blob:
        let mut blob = BlobBuilder::with_capacity(128 << 20);
        let bb_stem_conv = pack_wn_conv1d(
            st,
            &format!("{vpfx}backbone.channel_layers.0.0"),
            1,
            3,
            1,
            1,
            false,
            &mut blob,
        )?;
        let bb_stem_ln_w =
            blob.push_pod(&st.read_f32_vec(&format!("{vpfx}backbone.channel_layers.0.1.weight"))?);
        let bb_stem_ln_b =
            blob.push_pod(&st.read_f32_vec(&format!("{vpfx}backbone.channel_layers.0.1.bias"))?);

        let mut bb_mid_lns = Vec::new();
        let mut ci = 1usize;
        while st.contains(&format!("{vpfx}backbone.channel_layers.{ci}.0.weight")) {
            let lw = blob.push_pod(
                &st.read_f32_vec(&format!("{vpfx}backbone.channel_layers.{ci}.0.weight"))?,
            );
            let lb = blob
                .push_pod(&st.read_f32_vec(&format!("{vpfx}backbone.channel_layers.{ci}.0.bias"))?);
            let mc = pack_wn_conv1d(
                st,
                &format!("{vpfx}backbone.channel_layers.{ci}.1"),
                1,
                0,
                1,
                1,
                false,
                &mut blob,
            )?;
            bb_mid_lns.push((lw, lb, mc));
            ci += 1;
        }

        let num_bb_stages = bb_mid_lns.len() + 1;
        let mut bb_stages = Vec::with_capacity(num_bb_stages);
        for si in 0..num_bb_stages {
            let mut blks = Vec::new();
            let mut bi = 0usize;
            while st.contains(&format!("{vpfx}backbone.stages.{si}.{bi}.dwconv.weight")) {
                let bp = format!("{vpfx}backbone.stages.{si}.{bi}");
                let dim = st.meta(&format!("{bp}.dwconv.weight"))?.shape[0];
                let mlp_dim = st.meta(&format!("{bp}.pwconv1.weight"))?.shape[0];
                let dw =
                    pack_wn_conv1d(st, &format!("{bp}.dwconv"), 1, 3, 1, dim, false, &mut blob)?;
                let ln_w_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.norm.weight"))?);
                let ln_b_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.norm.bias"))?);
                let pw1_w_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.pwconv1.weight"))?);
                let pw1_b_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.pwconv1.bias"))?);
                let pw2_w_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.pwconv2.weight"))?);
                let pw2_b_off = blob.push_pod(&st.read_f32_vec(&format!("{bp}.pwconv2.bias"))?);
                let gk = format!("{bp}.gamma");
                let gamma_off = if st.contains(&gk) {
                    Some(blob.push_pod(&st.read_f32_vec(&gk)?))
                } else {
                    None
                };
                blks.push(VocoderConvNeXtBlock {
                    dw,
                    ln_w_off,
                    ln_b_off,
                    pw1_w_off,
                    pw1_b_off,
                    pw2_w_off,
                    pw2_b_off,
                    gamma_off,
                    dim,
                    mlp_dim,
                });
                bi += 1;
            }
            bb_stages.push(blks);
        }
        let bb_norm_w = blob.push_pod(&st.read_f32_vec(&format!("{vpfx}backbone.norm.weight"))?);
        let bb_norm_b = blob.push_pod(&st.read_f32_vec(&format!("{vpfx}backbone.norm.bias"))?);

        let pre_wk = wn_or_plain_weight_key(st, &format!("{vpfx}head.conv_pre"))
            .ok_or_else(|| anyhow::anyhow!("Missing {vpfx}head.conv_pre weight"))?;
        let pre_k = *st.meta(&pre_wk)?.shape.last().unwrap();
        let hifi_pre = pack_wn_conv1d(
            st,
            &format!("{vpfx}head.conv_pre"),
            1,
            (pre_k - 1) / 2,
            1,
            1,
            false,
            &mut blob,
        )?;

        let upsample_rates = [4usize, 4, 2, 2, 2, 2, 2];
        let mut hifi_ups = Vec::new();
        for (ui, &u) in upsample_rates.iter().enumerate() {
            let up_pfx = format!("{vpfx}head.ups.{ui}");
            let Some(up_wk) = wn_or_plain_weight_key(st, &up_pfx) else {
                break;
            };
            let uk = *st.meta(&up_wk)?.shape.last().unwrap();
            hifi_ups.push(pack_wn_conv1d(
                st,
                &up_pfx,
                u,
                (uk - u) / 2,
                1,
                1,
                true,
                &mut blob,
            )?);
        }

        let mut total_rb = 0usize;
        while wn_or_plain_weight_key(st, &format!("{vpfx}head.resblocks.{total_rb}.convs1.0"))
            .is_some()
        {
            total_rb += 1;
        }
        let hifi_num_kernels = (total_rb / hifi_ups.len().max(1)).max(1);
        let dils = [1usize, 3, 5];
        let mut hifi_resblocks = Vec::with_capacity(total_rb);
        for ri in 0..total_rb {
            let rp = format!("{vpfx}head.resblocks.{ri}");
            let r_wk = wn_or_plain_weight_key(st, &format!("{rp}.convs1.0"))
                .ok_or_else(|| anyhow::anyhow!("Missing {rp}.convs1.0 weight"))?;
            let rk = *st.meta(&r_wk)?.shape.last().unwrap();
            let convs1 = [
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs1.0"),
                    1,
                    (rk * dils[0] - dils[0]) / 2,
                    dils[0],
                    1,
                    false,
                    &mut blob,
                )?,
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs1.1"),
                    1,
                    (rk * dils[1] - dils[1]) / 2,
                    dils[1],
                    1,
                    false,
                    &mut blob,
                )?,
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs1.2"),
                    1,
                    (rk * dils[2] - dils[2]) / 2,
                    dils[2],
                    1,
                    false,
                    &mut blob,
                )?,
            ];
            let pad2 = (rk - 1) / 2;
            let convs2 = [
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs2.0"),
                    1,
                    pad2,
                    1,
                    1,
                    false,
                    &mut blob,
                )?,
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs2.1"),
                    1,
                    pad2,
                    1,
                    1,
                    false,
                    &mut blob,
                )?,
                pack_wn_conv1d(
                    st,
                    &format!("{rp}.convs2.2"),
                    1,
                    pad2,
                    1,
                    1,
                    false,
                    &mut blob,
                )?,
            ];
            hifi_resblocks.push(VocoderResBlock1 { convs1, convs2 });
        }

        let post_wk = wn_or_plain_weight_key(st, &format!("{vpfx}head.conv_post"))
            .ok_or_else(|| anyhow::anyhow!("Missing {vpfx}head.conv_post weight"))?;
        let post_k = *st.meta(&post_wk)?.shape.last().unwrap();
        let hifi_post = pack_wn_conv1d(
            st,
            &format!("{vpfx}head.conv_post"),
            1,
            (post_k - 1) / 2,
            1,
            1,
            false,
            &mut blob,
        )?;

        let host_bytes = blob.finish_vec();
        let (vmm, host_mirror, blob_bytes) = upload_blob_with_mirror(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            sample_rate: 44_100,
            scale_factor: 0.1786,
            shift_factor: -1.9091,
            dec_conv_in,
            dec_stages,
            dec_norm_out,
            dec_conv_out,
            enc_conv_in,
            enc_stages,
            enc_conv_out,
            bb_stem_conv,
            bb_stem_ln_w,
            bb_stem_ln_b,
            bb_mid_lns,
            bb_stages,
            bb_norm_w,
            bb_norm_b,
            hifi_pre,
            hifi_ups,
            hifi_resblocks,
            hifi_num_kernels,
            hifi_post,
            weights_vmm: vmm,
            host_mirror,
            blob_bytes,
        })
    }

    fn run_dcae_stage_item(
        item: &DcaeStageItem,
        x: Vec<f32>,
        b: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        match item {
            DcaeStageItem::Res { conv1, conv2, norm } => {
                let (mut y, _, _) = conv1.forward(&x, b, h, w);
                for v in &mut y {
                    *v = *v / (1.0 + (-*v).exp());
                }
                let (mut y, _, _) = conv2.forward(&y, b, h, w);
                norm.apply_nchw(&mut y, b, c, h * w);
                for (yv, &xv) in y.iter_mut().zip(x.iter()) {
                    *yv += xv;
                }
                (y, c, h, w)
            }
            DcaeStageItem::EffVit {
                to_q,
                to_k,
                to_v,
                ms_in,
                ms_out,
                to_out,
                attn_norm,
                head_dim,
                glu_inv,
                glu_dep,
                glu_pnt,
                glu_norm,
            } => {
                let hw = h * w;
                let mut qkv_base = vec![0.0f32; b * 3 * c * hw];
                for bi in 0..b {
                    for p in 0..hw {
                        for o in 0..c {
                            let mut sq = 0.0f32;
                            let mut sk = 0.0f32;
                            let mut sv = 0.0f32;
                            for i in 0..c {
                                let xv = x[(bi * c + i) * hw + p];
                                sq += xv * to_q[o * c + i];
                                sk += xv * to_k[o * c + i];
                                sv += xv * to_v[o * c + i];
                            }
                            qkv_base[(bi * 3 * c + o) * hw + p] = sq;
                            qkv_base[(bi * 3 * c + c + o) * hw + p] = sk;
                            qkv_base[(bi * 3 * c + 2 * c + o) * hw + p] = sv;
                        }
                    }
                }
                let n_scales = 1 + ms_in.len();
                let mut ms_cat = Vec::with_capacity(b * n_scales * 3 * c * hw);
                if b == 1 {
                    ms_cat.extend_from_slice(&qkv_base);
                    for (cin, cout) in ms_in.iter().zip(ms_out.iter()) {
                        let (t1, _, _) = cin.forward(&qkv_base, 1, h, w);
                        let (t2, _, _) = cout.forward(&t1, 1, h, w);
                        ms_cat.extend_from_slice(&t2);
                    }
                } else {
                    let mut scales = vec![qkv_base];
                    for (cin, cout) in ms_in.iter().zip(ms_out.iter()) {
                        let (t1, _, _) = cin.forward(&scales[0], b, h, w);
                        let (t2, _, _) = cout.forward(&t1, b, h, w);
                        scales.push(t2);
                    }
                    for bi in 0..b {
                        for sc in &scales {
                            let sl = 3 * c * hw;
                            ms_cat.extend_from_slice(&sc[bi * sl..(bi + 1) * sl]);
                        }
                    }
                }
                let total_heads = (n_scales * c) / *head_dim;
                let hd = *head_dim;
                let mut attn_cat = vec![0.0f32; b * total_heads * hd * hw];
                for bi in 0..b {
                    for hi in 0..total_heads {
                        let base = (bi * total_heads + hi) * 3 * hd * hw;
                        let q_sl = &ms_cat[base..base + hd * hw];
                        let k_sl = &ms_cat[base + hd * hw..base + 2 * hd * hw];
                        let v_sl = &ms_cat[base + 2 * hd * hw..base + 3 * hd * hw];
                        // Linear attention: V_pad [hd+1, hw] @ K^T [hw, hd] -> [hd+1, hd], then @ Q [hd, hw]
                        let mut vk = vec![0.0f32; (hd + 1) * hd];
                        for p in 0..hw {
                            for kd in 0..hd {
                                let kv = k_sl[kd * hw + p].max(0.0);
                                if kv == 0.0 {
                                    continue;
                                }
                                for vd in 0..hd {
                                    vk[vd * hd + kd] += v_sl[vd * hw + p] * kv;
                                }
                                vk[hd * hd + kd] += kv;
                            }
                        }
                        let dst_h = &mut attn_cat[(bi * total_heads + hi) * hd * hw
                            ..(bi * total_heads + hi + 1) * hd * hw];
                        for p in 0..hw {
                            let mut denom = 1e-15f32;
                            for kd in 0..hd {
                                denom += vk[hd * hd + kd] * q_sl[kd * hw + p].max(0.0);
                            }
                            let inv_d = 1.0 / denom;
                            for vd in 0..hd {
                                let mut num = 0.0f32;
                                for kd in 0..hd {
                                    num += vk[vd * hd + kd] * q_sl[kd * hw + p].max(0.0);
                                }
                                dst_h[vd * hw + p] = num * inv_d;
                            }
                        }
                    }
                }
                let in_proj_dim = total_heads * hd;
                let mut attn_out = vec![0.0f32; b * c * hw];
                for bi in 0..b {
                    for p in 0..hw {
                        for o in 0..c {
                            let mut s = 0.0f32;
                            for i in 0..in_proj_dim {
                                s += attn_cat[(bi * in_proj_dim + i) * hw + p]
                                    * to_out[o * in_proj_dim + i];
                            }
                            attn_out[(bi * c + o) * hw + p] = s;
                        }
                    }
                }
                attn_norm.apply_nchw(&mut attn_out, b, c, hw);
                for (yv, &xv) in attn_out.iter_mut().zip(x.iter()) {
                    *yv += xv;
                }

                // GLUMBConv:
                let (mut g1, _, _) = glu_inv.forward(&attn_out, b, h, w);
                for v in &mut g1 {
                    *v = *v / (1.0 + (-*v).exp());
                }
                let (g2, _, _) = glu_dep.forward(&g1, b, h, w);
                let half_ch = glu_dep.c_out / 2;
                let mut gated = vec![0.0f32; b * half_ch * hw];
                for bi in 0..b {
                    for ci in 0..half_ch {
                        for p in 0..hw {
                            let u = g2[(bi * 2 * half_ch + ci) * hw + p];
                            let g = g2[(bi * 2 * half_ch + half_ch + ci) * hw + p];
                            let sg = g / (1.0 + (-g).exp());
                            gated[(bi * half_ch + ci) * hw + p] = u * sg;
                        }
                    }
                }
                let (mut gp, _, _) = glu_pnt.forward(&gated, b, h, w);
                glu_norm.apply_nchw(&mut gp, b, c, hw);
                for (yv, &xv) in gp.iter_mut().zip(attn_out.iter()) {
                    *yv += xv;
                }
                (gp, c, h, w)
            }
            DcaeStageItem::Up {
                conv,
                in_ch,
                out_ch,
                interpolate,
            } => {
                let (oh, ow) = (h * 2, w * 2);
                let mut main_out = if *interpolate {
                    let mut up = vec![0.0f32; b * *in_ch * oh * ow];
                    for bi in 0..b {
                        for ci in 0..*in_ch {
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    up[((bi * *in_ch + ci) * oh + oy) * ow + ox] =
                                        x[((bi * *in_ch + ci) * h + oy / 2) * w + ox / 2];
                                }
                            }
                        }
                    }
                    conv.forward(&up, b, oh, ow).0
                } else {
                    let (cv, _, _) = conv.forward(&x, b, h, w);
                    let mut ps = vec![0.0f32; b * *out_ch * oh * ow];
                    for bi in 0..b {
                        for oc in 0..*out_ch {
                            for iy in 0..h {
                                for ix in 0..w {
                                    for dy in 0..2 {
                                        for dx in 0..2 {
                                            let sc = oc * 4 + dy * 2 + dx;
                                            ps[((bi * *out_ch + oc) * oh + iy * 2 + dy) * ow
                                                + ix * 2
                                                + dx] =
                                                cv[((bi * conv.c_out + sc) * h + iy) * w + ix];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ps
                };
                // Shortcut: repeat_interleave(repeats, dim=1) -> pixel_shuffle(2)
                let repeats = (*out_ch * 4) / *in_ch;
                for bi in 0..b {
                    for oc in 0..*out_ch {
                        for iy in 0..h {
                            for ix in 0..w {
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        let flat_c = oc * 4 + dy * 2 + dx;
                                        let ic = flat_c / repeats;
                                        main_out[((bi * *out_ch + oc) * oh + iy * 2 + dy) * ow
                                            + ix * 2
                                            + dx] += x[((bi * *in_ch + ic) * h + iy) * w + ix];
                                    }
                                }
                            }
                        }
                    }
                }
                (main_out, *out_ch, oh, ow)
            }
            DcaeStageItem::Down {
                conv,
                in_ch,
                out_ch,
            } => {
                let (mut main_out, oh, ow) = conv.forward(&x, b, h, w);
                let group_size = (*in_ch * 4) / *out_ch;
                for bi in 0..b {
                    for oc in 0..*out_ch {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let mut sum = 0.0f32;
                                for g in 0..group_size {
                                    let flat_c = oc * group_size + g;
                                    let ic = flat_c / 4;
                                    let dy = (flat_c % 4) / 2;
                                    let dx = flat_c % 2;
                                    sum +=
                                        x[((bi * *in_ch + ic) * h + oy * 2 + dy) * w + ox * 2 + dx];
                                }
                                main_out[((bi * *out_ch + oc) * oh + oy) * ow + ox] +=
                                    sum / (group_size as f32);
                            }
                        }
                    }
                }
                (main_out, *out_ch, oh, ow)
            }
        }
    }

    fn run_vocoder_mel_to_wav(
        &mut self,
        mel_2_128_t: &[f32],
        n_mel_frames: usize,
    ) -> Result<Vec<f32>> {
        if self.weights_vmm.is_unmapped() {
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)?;
        }
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let b = 2usize; // stereo channels processed as batch=2

        // Run ConvNeXt backbone on CPU/GPU hybrid (T_mel is tiny, e.g. 64..1024 frames, then HiFiGAN upsamples 512x on GPU!):
        let host_blob = self.host_mirror.as_ref().unwrap().0.as_slice();
        let read_host_f32 = |off: usize, len: usize| -> &[f32] {
            bytemuck::cast_slice(&host_blob[off..off + len * 4])
        };

        let apply_cf_ln = |buf: &mut [f32], ch: usize, l: usize, w_off: usize, b_off: usize| {
            let lw = read_host_f32(w_off, ch);
            let lb = read_host_f32(b_off, ch);
            for bi in 0..b {
                for t in 0..l {
                    let mut mean = 0.0f32;
                    for c in 0..ch {
                        mean += buf[(bi * ch + c) * l + t];
                    }
                    mean /= ch as f32;
                    let mut var = 0.0f32;
                    for c in 0..ch {
                        let d = buf[(bi * ch + c) * l + t] - mean;
                        var += d * d;
                    }
                    let inv = 1.0f32 / (var / (ch as f32) + 1e-6).sqrt();
                    for c in 0..ch {
                        let idx = (bi * ch + c) * l + t;
                        buf[idx] = (buf[idx] - mean) * inv * lw[c] + lb[c];
                    }
                }
            }
        };

        let max_samples = n_mel_frames * 512;
        let max_gpu_elems = b * 1024 * (max_samples / 4).max(n_mel_frames).max(64);
        let gpu_bytes = (max_gpu_elems.max(b * 256 * max_samples) * 4).max(4096);
        let buf_x = VmmAllocation::alloc(&self.backend, gpu_bytes)?;
        let buf_a = VmmAllocation::alloc(&self.backend, gpu_bytes)?;
        let buf_b = VmmAllocation::alloc(&self.backend, gpu_bytes)?;
        let buf_acc = VmmAllocation::alloc(&self.backend, gpu_bytes)?;

        unsafe {
            self.backend.h2d_copy_sync(
                (buf_a.as_ptr() as usize) as *mut c_void,
                bytemuck::cast_slice(mel_2_128_t),
            )
        }?;

        // Stem conv1d with replicate pad_mode=1:
        unsafe {
            let b_ptr = self
                .bb_stem_conv
                .b_off
                .map(|o| w_base.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            dk_conv1d_f32(
                buf_a.as_ptr() as usize as *const f32,
                w_base.add(self.bb_stem_conv.w_off) as *const f32,
                b_ptr,
                buf_x.as_ptr() as usize as *mut f32,
                b as i32,
                self.bb_stem_conv.c_in as i32,
                n_mel_frames as i32,
                self.bb_stem_conv.c_out as i32,
                n_mel_frames as i32,
                self.bb_stem_conv.k as i32,
                1,
                self.bb_stem_conv.pad as i32,
                1,
                1,
                1,
                stream,
            );
        }
        let mut cur_ch = self.bb_stem_conv.c_out;
        let mut cur_host = vec![0.0f32; b * cur_ch * n_mel_frames];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut cur_host),
                (buf_x.as_ptr() as usize) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        apply_cf_ln(
            &mut cur_host,
            cur_ch,
            n_mel_frames,
            self.bb_stem_ln_w,
            self.bb_stem_ln_b,
        );

        for si in 0..self.bb_stages.len() {
            if si > 0 {
                let (lw, lb, mc) = self.bb_mid_lns[si - 1];
                apply_cf_ln(&mut cur_host, cur_ch, n_mel_frames, lw, lb);
                let mw = read_host_f32(mc.w_off, mc.c_out * mc.c_in);
                let mb = mc.b_off.map(|o| read_host_f32(o, mc.c_out));
                let mut next_h = vec![0.0f32; b * mc.c_out * n_mel_frames];
                for bi in 0..b {
                    for o in 0..mc.c_out {
                        let bv = mb.map(|s| s[o]).unwrap_or(0.0);
                        for t in 0..n_mel_frames {
                            let mut s = bv;
                            for i in 0..mc.c_in {
                                s += cur_host[(bi * mc.c_in + i) * n_mel_frames + t]
                                    * mw[o * mc.c_in + i];
                            }
                            next_h[(bi * mc.c_out + o) * n_mel_frames + t] = s;
                        }
                    }
                }
                cur_ch = mc.c_out;
                cur_host = next_h;
            }
            for blk in &self.bb_stages[si] {
                let dw_w = read_host_f32(blk.dw.w_off, blk.dim * blk.dw.k);
                let dw_b = blk.dw.b_off.map(|o| read_host_f32(o, blk.dim));
                let ln_w = read_host_f32(blk.ln_w_off, blk.dim);
                let ln_b = read_host_f32(blk.ln_b_off, blk.dim);
                let pw1_w = read_host_f32(blk.pw1_w_off, blk.mlp_dim * blk.dim);
                let pw1_b = read_host_f32(blk.pw1_b_off, blk.mlp_dim);
                let pw2_w = read_host_f32(blk.pw2_w_off, blk.dim * blk.mlp_dim);
                let pw2_b = read_host_f32(blk.pw2_b_off, blk.dim);
                let gamma = blk.gamma_off.map(|o| read_host_f32(o, blk.dim));

                let mut dw_out = vec![0.0f32; b * blk.dim * n_mel_frames];
                for bi in 0..b {
                    for c in 0..blk.dim {
                        let bv = dw_b.map(|s| s[c]).unwrap_or(0.0);
                        for t in 0..n_mel_frames {
                            let mut s = bv;
                            for k in 0..blk.dw.k {
                                let it = t as isize + k as isize - blk.dw.pad as isize;
                                if it >= 0 && it < n_mel_frames as isize {
                                    s += cur_host[(bi * blk.dim + c) * n_mel_frames + it as usize]
                                        * dw_w[c * blk.dw.k + k];
                                }
                            }
                            dw_out[(bi * blk.dim + c) * n_mel_frames + t] = s;
                        }
                    }
                }
                let mut col = vec![0.0f32; blk.dim];
                let mut hid = vec![0.0f32; blk.mlp_dim];
                for bi in 0..b {
                    for t in 0..n_mel_frames {
                        let mut mean = 0.0f32;
                        for c in 0..blk.dim {
                            col[c] = dw_out[(bi * blk.dim + c) * n_mel_frames + t];
                            mean += col[c];
                        }
                        mean /= blk.dim as f32;
                        let mut var = 0.0f32;
                        for c in 0..blk.dim {
                            let d = col[c] - mean;
                            var += d * d;
                        }
                        let inv = 1.0f32 / (var / (blk.dim as f32) + 1e-6).sqrt();
                        for c in 0..blk.dim {
                            col[c] = (col[c] - mean) * inv * ln_w[c] + ln_b[c];
                        }
                        for m in 0..blk.mlp_dim {
                            let mut s = pw1_b[m];
                            for c in 0..blk.dim {
                                s += col[c] * pw1_w[m * blk.dim + c];
                            }
                            // Exact GELU
                            hid[m] = 0.5
                                * s
                                * (1.0 + (0.7978845608f32 * (s + 0.044715f32 * s * s * s)).tanh());
                        }
                        for c in 0..blk.dim {
                            let mut s = pw2_b[c];
                            for m in 0..blk.mlp_dim {
                                s += hid[m] * pw2_w[c * blk.mlp_dim + m];
                            }
                            if let Some(gm) = gamma {
                                s *= gm[c];
                            }
                            cur_host[(bi * blk.dim + c) * n_mel_frames + t] += s;
                        }
                    }
                }
            }
        }
        apply_cf_ln(
            &mut cur_host,
            cur_ch,
            n_mel_frames,
            self.bb_norm_w,
            self.bb_norm_b,
        );

        // Upload backbone features `[2, 512, n_mel_frames]` and run 512x HiFiGAN upsampler on GPU!
        unsafe {
            self.backend.h2d_copy_sync(
                (buf_a.as_ptr() as usize) as *mut c_void,
                bytemuck::cast_slice(&cur_host),
            )
        }?;

        let mut l = n_mel_frames;
        let inv_nk = 1.0f32 / (self.hifi_num_kernels as f32);
        unsafe {
            let x_ptr = buf_x.as_ptr() as usize as *mut f32;
            let a_ptr = buf_a.as_ptr() as usize as *mut f32;
            let b_ptr = buf_b.as_ptr() as usize as *mut f32;
            let acc_ptr = buf_acc.as_ptr() as usize as *mut f32;

            l = AudioOobleckVaeEngine::run_conv1d(
                a_ptr,
                x_ptr,
                &self.hifi_pre,
                w_base,
                b,
                l,
                stream,
            );
            for (ui, up) in self.hifi_ups.iter().enumerate() {
                dk_silu_f32(x_ptr, a_ptr, (b * up.c_in * l) as i64, stream);
                l = AudioOobleckVaeEngine::run_conv_transpose1d(
                    a_ptr, x_ptr, up, w_base, b, l, stream,
                );
                let stage_elems = b * up.c_out * l;
                for ki in 0..self.hifi_num_kernels {
                    let rb = &self.hifi_resblocks[ui * self.hifi_num_kernels + ki];
                    dinkster_hal::d2d_copy_async(
                        a_ptr as *mut c_void,
                        x_ptr as *const c_void,
                        stage_elems * 4,
                        stream,
                    )?;
                    for di in 0..3 {
                        dk_silu_f32(a_ptr, b_ptr, stage_elems as i64, stream);
                        AudioOobleckVaeEngine::run_conv1d(
                            b_ptr,
                            acc_ptr,
                            &rb.convs1[di],
                            w_base,
                            b,
                            l,
                            stream,
                        );
                        dk_silu_f32(acc_ptr, b_ptr, stage_elems as i64, stream);
                        AudioOobleckVaeEngine::run_conv1d(
                            b_ptr,
                            acc_ptr,
                            &rb.convs2[di],
                            w_base,
                            b,
                            l,
                            stream,
                        );
                        dk_add_inplace_f32(a_ptr, acc_ptr, stage_elems as i64, stream);
                    }
                    if ki == 0 {
                        dinkster_hal::d2d_copy_async(
                            b_ptr as *mut c_void,
                            a_ptr as *const c_void,
                            stage_elems * 4,
                            stream,
                        )?;
                    } else {
                        dk_add_inplace_f32(b_ptr, a_ptr, stage_elems as i64, stream);
                    }
                }
                dinkster_kernels::dk_clamp_scale_f32(
                    b_ptr,
                    inv_nk,
                    -1e9,
                    1e9,
                    stage_elems as i64,
                    stream,
                );
                dinkster_hal::d2d_copy_async(
                    x_ptr as *mut c_void,
                    b_ptr as *const c_void,
                    stage_elems * 4,
                    stream,
                )?;
            }
            dk_silu_f32(x_ptr, a_ptr, (b * self.hifi_post.c_in * l) as i64, stream);
            l = AudioOobleckVaeEngine::run_conv1d(
                a_ptr,
                x_ptr,
                &self.hifi_post,
                w_base,
                b,
                l,
                stream,
            );
        }

        let mut wav = vec![0.0f32; b * l];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut wav),
                (buf_x.as_ptr() as usize) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        for v in &mut wav {
            *v = v.tanh();
        }
        Ok(wav)
    }

    /// Decodes `[B, 8, 16, T_lat]` `ACE-Step v1` latents into `[B, 2, 4096 * T_lat]` `44.1 kHz` stereo audio.
    pub fn decode_latent_f32(
        &mut self,
        latent: &[f32],
        b: usize,
        c: usize,
        h: usize,
        t_lat: usize,
    ) -> Result<(Vec<f32>, [usize; 3])> {
        if c != 8 || h != 16 {
            bail!("MusicDCAE expected [B, 8, 16, T] latent, got [{b}, {c}, {h}, {t_lat}]");
        }
        let samples_per_item = t_lat * 8 * 512;
        let mut all_wavs = Vec::with_capacity(b * 2 * samples_per_item);

        for bi in 0..b {
            let item_len = c * h * t_lat;
            let mut z = latent[bi * item_len..(bi + 1) * item_len].to_vec();
            for v in &mut z {
                *v = *v / self.scale_factor + self.shift_factor;
            }
            // in_shortcut: repeat_interleave(1024 / 8 = 128) + conv_in
            let (mut cur, mut ch_h, mut ch_w) = self.dec_conv_in.forward(&z, 1, h, t_lat);
            let mut cur_c = self.dec_conv_in.c_out;
            let repeats = cur_c / c;
            for oc in 0..cur_c {
                let ic = oc / repeats;
                for p in 0..(h * t_lat) {
                    cur[oc * h * t_lat + p] += z[ic * h * t_lat + p];
                }
            }
            for stage in &self.dec_stages {
                for item in stage {
                    let (nx, nc, nh, nw) =
                        Self::run_dcae_stage_item(item, cur, 1, cur_c, ch_h, ch_w);
                    cur = nx;
                    cur_c = nc;
                    ch_h = nh;
                    ch_w = nw;
                }
            }
            self.dec_norm_out
                .apply_nchw(&mut cur, 1, cur_c, ch_h * ch_w);
            for v in &mut cur {
                *v = v.max(0.0);
            }
            let (mut mels, mel_h, mel_w) = self.dec_conv_out.forward(&cur, 1, ch_h, ch_w);
            // Unnormalize mel from [-1, 1] -> [-11, 3]:
            for v in &mut mels {
                *v = (*v * 0.5 + 0.5) * 14.0 - 11.0;
            }
            if mel_h != 128 {
                bail!("Unexpected DCAE mel height {mel_h}, expected 128");
            }
            let wav_2_l = self.run_vocoder_mel_to_wav(&mels, mel_w)?;
            all_wavs.extend_from_slice(&wav_2_l);
        }
        Ok((all_wavs, [b, 2, samples_per_item]))
    }

    /// Encodes `[B, 2, 128, T_mel]` normalized mel-spectrogram or `[B, 2, T_wav]` waveform into `[B, 8, 16, T_lat]`.
    pub fn encode_mel_f32(
        &self,
        mel: &[f32],
        b: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, [usize; 4])> {
        let (Some(enc_in), Some(enc_out)) = (&self.enc_conv_in, &self.enc_conv_out) else {
            bail!("MusicDCAE archive does not contain encoder weights");
        };
        if c != 2 || h != 128 {
            bail!("MusicDCAE encode_mel expected [B, 2, 128, T_mel], got [{b}, {c}, {h}, {w}]");
        }
        let mut norm_mel = mel.to_vec();
        for v in &mut norm_mel {
            *v = ((*v - (-11.0)) / 14.0 - 0.5) / 0.5;
        }
        let (mut cur, mut ch_h, mut ch_w) = enc_in.forward(&norm_mel, b, h, w);
        let mut cur_c = enc_in.c_out;
        for stage in &self.enc_stages {
            for item in stage {
                let (nx, nc, nh, nw) = Self::run_dcae_stage_item(item, cur, b, cur_c, ch_h, ch_w);
                cur = nx;
                cur_c = nc;
                ch_h = nh;
                ch_w = nw;
            }
        }
        let (mut z, oh, ow) = enc_out.forward(&cur, b, ch_h, ch_w);
        let group_size = cur_c / enc_out.c_out;
        let hw = oh * ow;
        for bi in 0..b {
            for oc in 0..enc_out.c_out {
                for p in 0..hw {
                    let mut s = 0.0f32;
                    for g in 0..group_size {
                        s += cur[(bi * cur_c + oc * group_size + g) * hw + p];
                    }
                    let idx = (bi * enc_out.c_out + oc) * hw + p;
                    z[idx] =
                        (z[idx] + s / (group_size as f32) - self.shift_factor) * self.scale_factor;
                }
            }
        }
        Ok((z, [b, enc_out.c_out, oh, ow]))
    }
}

impl ParkableStage for MusicDcaeVocoderEngine {
    fn stage_name(&self) -> &str {
        "music_dcae_vocoder"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        park_vmm_with_mirror(&self.backend, &mut self.weights_vmm, &mut self.host_mirror)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)
    }
}

// ============================================================================
// 3. StableAudioOpenEngine (`Stable Audio Open 1.0` `AudioDiffusionTransformer`)
// ============================================================================

struct StableAudioBlockSpec {
    pre_norm_w: usize,
    pre_norm_b: usize,
    to_qkv: LinearSpec,
    to_out: LinearSpec,
    cross_norm_w: usize,
    cross_norm_b: usize,
    cross_q: LinearSpec,
    cross_kv: LinearSpec,
    cross_out: LinearSpec,
    ff_norm_w: usize,
    ff_norm_b: usize,
    ff_in: LinearSpec,
    ff_out: LinearSpec,
}

pub struct StableAudioOpenEngine {
    backend: Arc<CudaBackend>,
    pub io_channels: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub cross_kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub depth: usize,
    preprocess_w: Vec<f32>,
    postprocess_w: Vec<f32>,
    ts_fourier_w: Vec<f32>,
    ts_mlp0_w: Vec<f32>,
    ts_mlp0_b: Vec<f32>,
    ts_mlp2_w: Vec<f32>,
    ts_mlp2_b: Vec<f32>,
    sec_start_fourier_w: Option<Vec<f32>>,
    sec_start_proj_w: Option<Vec<f32>>,
    sec_start_proj_b: Option<Vec<f32>>,
    sec_total_fourier_w: Option<Vec<f32>>,
    sec_total_proj_w: Option<Vec<f32>>,
    sec_total_proj_b: Option<Vec<f32>>,
    cond_mlp0_w: Vec<f32>,
    cond_mlp2_w: Vec<f32>,
    glob_mlp0_w: Vec<f32>,
    glob_mlp2_w: Vec<f32>,
    inv_freq: Vec<f32>,
    proj_in: LinearSpec,
    proj_out: LinearSpec,
    blocks: Vec<StableAudioBlockSpec>,
    weights_vmm: VmmAllocation,
    host_mirror: Option<(PinnedHostBuffer, usize)>,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    zero_bias_off: usize,
}

impl StableAudioOpenEngine {
    pub fn cross_context_dim(&self) -> usize {
        self.cond_mlp0_w.len() / self.embed_dim.max(1)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn is_stable_audio_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.model.transformer.layers.0.self_attn.to_qkv.weight")
            || st.contains("transformer.layers.0.self_attn.to_qkv.weight")
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mpfx = if st.contains("model.model.transformer.layers.0.self_attn.to_qkv.weight") {
            "model.model."
        } else {
            ""
        };

        let proj_in_sh = &st
            .meta(&format!("{mpfx}transformer.project_in.weight"))?
            .shape;
        let embed_dim = proj_in_sh[0];
        let io_channels = proj_in_sh[1];
        let head_dim = 64usize;
        let num_heads = embed_dim / head_dim;
        let cross_kv_dim = st
            .meta(&format!(
                "{mpfx}transformer.layers.0.cross_attn.to_kv.weight"
            ))?
            .shape[0]
            / 2;
        let cross_kv_heads = cross_kv_dim / head_dim;

        let inv_freq_k = format!("{mpfx}transformer.rotary_pos_emb.inv_freq");
        let inv_freq = if st.contains(&inv_freq_k) {
            st.read_f32_vec(&inv_freq_k)?
        } else {
            (0..16)
                .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / 32.0))
                .collect()
        };
        let rot_dim = inv_freq.len() * 2;

        let mut depth = 0usize;
        while st.contains(&format!(
            "{mpfx}transformer.layers.{depth}.self_attn.to_qkv.weight"
        )) {
            depth += 1;
        }

        let preprocess_w = st.read_f32_vec(&format!("{mpfx}preprocess_conv.weight"))?;
        let postprocess_w = st.read_f32_vec(&format!("{mpfx}postprocess_conv.weight"))?;
        let ts_fourier_w = st.read_f32_vec(&format!("{mpfx}timestep_features.weight"))?;
        let ts_mlp0_w = st.read_f32_vec(&format!("{mpfx}to_timestep_embed.0.weight"))?;
        let ts_mlp0_b = st.read_f32_vec(&format!("{mpfx}to_timestep_embed.0.bias"))?;
        let ts_mlp2_w = st.read_f32_vec(&format!("{mpfx}to_timestep_embed.2.weight"))?;
        let ts_mlp2_b = st.read_f32_vec(&format!("{mpfx}to_timestep_embed.2.bias"))?;
        let cond_mlp0_w = st.read_f32_vec(&format!("{mpfx}to_cond_embed.0.weight"))?;
        let cond_mlp2_w = st.read_f32_vec(&format!("{mpfx}to_cond_embed.2.weight"))?;
        let glob_mlp0_w = st.read_f32_vec(&format!("{mpfx}to_global_embed.0.weight"))?;
        let glob_mlp2_w = st.read_f32_vec(&format!("{mpfx}to_global_embed.2.weight"))?;

        let read_opt_any = |keys: &[&str]| -> Result<Option<Vec<f32>>> {
            for k in keys {
                if st.contains(k) {
                    return Ok(Some(st.read_f32_vec(k)?));
                }
            }
            Ok(None)
        };
        let sec_start_fourier_w = read_opt_any(&[
            "conditioner.conditioners.seconds_start.embedder.embedding.0.weights",
            "conditioner.conditioners.seconds_start.embedder.0.weight",
        ])?;
        let sec_start_proj_w = read_opt_any(&[
            "conditioner.conditioners.seconds_start.embedder.embedding.1.weight",
            "conditioner.conditioners.seconds_start.embedder.1.weight",
        ])?;
        let sec_start_proj_b = read_opt_any(&[
            "conditioner.conditioners.seconds_start.embedder.embedding.1.bias",
            "conditioner.conditioners.seconds_start.embedder.1.bias",
        ])?;
        let sec_total_fourier_w = read_opt_any(&[
            "conditioner.conditioners.seconds_total.embedder.embedding.0.weights",
            "conditioner.conditioners.seconds_total.embedder.0.weight",
        ])?;
        let sec_total_proj_w = read_opt_any(&[
            "conditioner.conditioners.seconds_total.embedder.embedding.1.weight",
            "conditioner.conditioners.seconds_total.embedder.1.weight",
        ])?;
        let sec_total_proj_b = read_opt_any(&[
            "conditioner.conditioners.seconds_total.embedder.embedding.1.bias",
            "conditioner.conditioners.seconds_total.embedder.1.bias",
        ])?;

        let mut blob = BlobBuilder::with_capacity(2 << 30);
        let zeros_bf16 = vec![bf16::from_f32(0.0); embed_dim];
        let zero_bias_off = blob.push_pod(&zeros_bf16);

        let pack_ln_gb = |pfx: &str, b: &mut BlobBuilder| -> Result<(usize, usize)> {
            let gk = if st.contains(&format!("{pfx}.gamma")) {
                format!("{pfx}.gamma")
            } else {
                format!("{pfx}.weight")
            };
            let g_bf16: Vec<bf16> = st
                .read_f32_vec(&gk)?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let w_off = b.push_pod(&g_bf16);
            let bk_beta = format!("{pfx}.beta");
            let bk_bias = format!("{pfx}.bias");
            let b_off = if st.contains(&bk_beta) {
                let b_bf16: Vec<bf16> = st
                    .read_f32_vec(&bk_beta)?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                b.push_pod(&b_bf16)
            } else if st.contains(&bk_bias) {
                let b_bf16: Vec<bf16> = st
                    .read_f32_vec(&bk_bias)?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                b.push_pod(&b_bf16)
            } else {
                zero_bias_off
            };
            Ok((w_off, b_off))
        };

        let proj_in = pack_linear(
            st,
            &format!("{mpfx}transformer.project_in"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let proj_out = pack_linear(
            st,
            &format!("{mpfx}transformer.project_out"),
            DType::BF16,
            None,
            &mut blob,
        )?;

        let mut blocks = Vec::with_capacity(depth);
        for li in 0..depth {
            let lp = format!("{mpfx}transformer.layers.{li}");
            let (pre_norm_w, pre_norm_b) = pack_ln_gb(&format!("{lp}.pre_norm"), &mut blob)?;
            let cross_norm_pfx = if st.contains(&format!("{lp}.cross_attend_norm.gamma"))
                || st.contains(&format!("{lp}.cross_attend_norm.weight"))
            {
                format!("{lp}.cross_attend_norm")
            } else {
                format!("{lp}.cross_attn_norm")
            };
            let (cross_norm_w, cross_norm_b) = pack_ln_gb(&cross_norm_pfx, &mut blob)?;
            let (ff_norm_w, ff_norm_b) = pack_ln_gb(&format!("{lp}.ff_norm"), &mut blob)?;
            blocks.push(StableAudioBlockSpec {
                pre_norm_w,
                pre_norm_b,
                to_qkv: pack_linear(
                    st,
                    &format!("{lp}.self_attn.to_qkv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                to_out: pack_linear(
                    st,
                    &format!("{lp}.self_attn.to_out"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_norm_w,
                cross_norm_b,
                cross_q: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.to_q"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_kv: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.to_kv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_out: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.to_out"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                ff_norm_w,
                ff_norm_b,
                ff_in: pack_linear(
                    st,
                    &format!("{lp}.ff.ff.0.proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                ff_out: pack_linear(st, &format!("{lp}.ff.ff.2"), DType::BF16, None, &mut blob)?,
            });
        }

        let host_bytes = blob.finish_vec();
        let (vmm, host_mirror, blob_bytes) = upload_blob_with_mirror(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            io_channels,
            embed_dim,
            num_heads,
            cross_kv_heads,
            head_dim,
            rot_dim,
            depth,
            preprocess_w,
            postprocess_w,
            ts_fourier_w,
            ts_mlp0_w,
            ts_mlp0_b,
            ts_mlp2_w,
            ts_mlp2_b,
            sec_start_fourier_w,
            sec_start_proj_w,
            sec_start_proj_b,
            sec_total_fourier_w,
            sec_total_proj_w,
            sec_total_proj_b,
            cond_mlp0_w,
            cond_mlp2_w,
            glob_mlp0_w,
            glob_mlp2_w,
            inv_freq,
            proj_in,
            proj_out,
            blocks,
            weights_vmm: vmm,
            host_mirror,
            blob_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
            zero_bias_off,
        })
    }

    fn eval_number_cond(
        val: f32,
        min_v: f32,
        max_v: f32,
        fw: &[f32],
        pw: &[f32],
        pb: &[f32],
    ) -> Vec<f32> {
        let norm = ((val.clamp(min_v, max_v) - min_v) / (max_v - min_v)).clamp(0.0, 1.0);
        let half = fw.len();
        let mut feat = Vec::with_capacity(2 * half + 1);
        for &w in fw {
            feat.push((2.0 * std::f32::consts::PI * norm * w).cos());
        }
        for &w in fw {
            feat.push((2.0 * std::f32::consts::PI * norm * w).sin());
        }
        feat.push(norm);
        let out_d = pb.len();
        let in_d = feat.len();
        let mut out = vec![0.0f32; out_d];
        for o in 0..out_d {
            let mut s = pb[o];
            for i in 0..in_d {
                s += feat[i] * pw[o * in_d + i];
            }
            out[o] = s;
        }
        out
    }

    fn linear_cpu(x: &[f32], w: &[f32], b: Option<&[f32]>, out_d: usize, in_d: usize) -> Vec<f32> {
        let rows = x.len() / in_d;
        let mut out = vec![0.0f32; rows * out_d];
        for r in 0..rows {
            for o in 0..out_d {
                let mut s = b.map(|bv| bv[o]).unwrap_or(0.0);
                for i in 0..in_d {
                    s += x[r * in_d + i] * w[o * in_d + i];
                }
                out[r * out_d + o] = s;
            }
        }
        out
    }

    /// Runs `Stable Audio Open 1.0` on scaled input `x_in` (`[B, 64, T]`) at continuous `t_phi = atan(sigma) / (pi/2)`.
    pub fn forward_f32(
        &mut self,
        x_bct: &[f32],
        b: usize,
        t_len: usize,
        t_phi: f32,
        cond_ctx_f32: &[f32],
        s_txt: usize,
        ctx_dim: usize,
        seconds_start: f32,
        seconds_total: f32,
    ) -> Result<Vec<f32>> {
        if self.weights_vmm.is_unmapped() {
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)?;
        }
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let d = self.embed_dim;
        let c = self.io_channels;

        // 1. Residual 1x1 `preprocess_conv` + transpose `[B, 64, T]` -> `[B, T, 64]` BF16:
        let mut x_bt64_bf16 = vec![bf16::from_f32(0.0); b * t_len * c];
        for bi in 0..b {
            for ti in 0..t_len {
                for oc in 0..c {
                    let mut s = x_bct[(bi * c + oc) * t_len + ti];
                    for ic in 0..c {
                        s += x_bct[(bi * c + ic) * t_len + ti] * self.preprocess_w[oc * c + ic];
                    }
                    x_bt64_bf16[(bi * t_len + ti) * c + oc] = bf16::from_f32(s);
                }
            }
        }

        // 2. Timestep FourierFeatures + `NumberConditioner` (`seconds_start`, `seconds_total`):
        let half_f = self.ts_fourier_w.len();
        let mut ts_feat = Vec::with_capacity(2 * half_f);
        for &w in &self.ts_fourier_w {
            ts_feat.push((2.0 * std::f32::consts::PI * t_phi * w).cos());
        }
        for &w in &self.ts_fourier_w {
            ts_feat.push((2.0 * std::f32::consts::PI * t_phi * w).sin());
        }
        let mut ts_h = Self::linear_cpu(
            &ts_feat,
            &self.ts_mlp0_w,
            Some(&self.ts_mlp0_b),
            d,
            2 * half_f,
        );
        for v in &mut ts_h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let ts_emb = Self::linear_cpu(&ts_h, &self.ts_mlp2_w, Some(&self.ts_mlp2_b), d, d);

        let start_768 = if let (Some(fw), Some(pw), Some(pb)) = (
            &self.sec_start_fourier_w,
            &self.sec_start_proj_w,
            &self.sec_start_proj_b,
        ) {
            Self::eval_number_cond(seconds_start, 0.0, 512.0, fw, pw, pb)
        } else {
            vec![0.0f32; 768]
        };
        let total_768 = if let (Some(fw), Some(pw), Some(pb)) = (
            &self.sec_total_fourier_w,
            &self.sec_total_proj_w,
            &self.sec_total_proj_b,
        ) {
            Self::eval_number_cond(seconds_total, 0.0, 512.0, fw, pw, pb)
        } else {
            vec![0.0f32; 768]
        };
        let mut global_in = Vec::with_capacity(1536);
        global_in.extend_from_slice(&start_768);
        global_in.extend_from_slice(&total_768);
        let mut glob_h = Self::linear_cpu(&global_in, &self.glob_mlp0_w, None, d, 1536);
        for v in &mut glob_h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let glob_emb = Self::linear_cpu(&glob_h, &self.glob_mlp2_w, None, d, d);
        let prepend_bf16: Vec<bf16> = (0..d)
            .map(|i| bf16::from_f32(ts_emb[i] + glob_emb[i]))
            .collect();

        // Cross-attn tokens `[B, s_txt + 2, 768]` -> `to_cond_embed` (`768 -> 768 -> 768`):
        let s_cond = s_txt + 2;
        let b_in_ctx = if s_txt > 0 && ctx_dim > 0 {
            (cond_ctx_f32.len() / (s_txt * ctx_dim)).max(1)
        } else {
            1
        };
        let mut cond_seq = vec![0.0f32; b * s_cond * 768];
        for bi in 0..b {
            let src_b = bi.min(b_in_ctx - 1);
            for si in 0..s_txt {
                let copy_d = ctx_dim.min(768);
                let src_off = (src_b * s_txt + si) * ctx_dim;
                let dst_off = (bi * s_cond + si) * 768;
                cond_seq[dst_off..dst_off + copy_d]
                    .copy_from_slice(&cond_ctx_f32[src_off..src_off + copy_d]);
            }
            cond_seq[(bi * s_cond + s_txt) * 768..(bi * s_cond + s_txt + 1) * 768]
                .copy_from_slice(&start_768);
            cond_seq[(bi * s_cond + s_txt + 1) * 768..(bi * s_cond + s_txt + 2) * 768]
                .copy_from_slice(&total_768);
        }
        let mut cond_h = Self::linear_cpu(&cond_seq, &self.cond_mlp0_w, None, 768, 768);
        for v in &mut cond_h {
            *v = *v / (1.0 + (-*v).exp());
        }
        let cond_proj = Self::linear_cpu(&cond_h, &self.cond_mlp2_w, None, 768, 768);
        let cond_bf16: Vec<bf16> = cond_proj.into_iter().map(bf16::from_f32).collect();

        // 3. Partial 32-dim split-half RoPE tables for `seq_total = 1 + t_len`:
        let seq_total = 1 + t_len;
        let half_rot = self.rot_dim / 2;
        let mut cos_tab = vec![0.0f32; seq_total * half_rot];
        let mut sin_tab = vec![0.0f32; seq_total * half_rot];
        for pos in 0..seq_total {
            for j in 0..half_rot {
                let ang = (pos as f32) * self.inv_freq[j];
                cos_tab[pos * half_rot + j] = ang.cos();
                sin_tab[pos * half_rot + j] = ang.sin();
            }
        }

        // 4. Allocate/reuse device scratch:
        let align = |n: usize| (n + 255) & !255;
        let in_bytes = align(b * t_len * c * 2);
        let x_bytes = align(b * seq_total * d * 2);
        let norm_bytes = align(b * seq_total * d * 2);
        let qkv_bytes = align(b * seq_total * 3 * d * 2);
        let attn_bytes = align(b * seq_total * d * 2);
        let cond_bytes = align(b * s_cond * 768 * 2);
        let ckv_bytes = align(b * s_cond * 2 * self.cross_kv_heads * self.head_dim * 2);
        let ff_in_bytes = align(b * seq_total * 12288 * 2);
        let ff_swap_bytes = align(b * seq_total * 12288 * 2);
        let ff_mid_bytes = align(b * seq_total * 6144 * 2);
        let rope_bytes = align(seq_total * half_rot * 4);
        let lin_scratch_bytes = align(b * seq_total * 12288 * 2 + 16 * 1024 * 1024);
        let needed = in_bytes
            + x_bytes
            + norm_bytes
            + qkv_bytes
            + attn_bytes
            + cond_bytes
            + ckv_bytes
            + ff_in_bytes
            + ff_swap_bytes
            + ff_mid_bytes
            + 2 * rope_bytes
            + lin_scratch_bytes;
        if self.scratch_cap < needed || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.scratch_cap = needed;
        }
        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
        let mut cur = s_base;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_in = take(in_bytes);
        let d_x = take(x_bytes);
        let d_norm = take(norm_bytes);
        let d_qkv = take(qkv_bytes);
        let d_attn = take(attn_bytes);
        let d_cond = take(cond_bytes);
        let d_ckv = take(ckv_bytes);
        let d_ff_in = take(ff_in_bytes);
        let d_ff_swap = take(ff_swap_bytes);
        let d_ff_mid = take(ff_mid_bytes);
        let d_cos = take(rope_bytes);
        let d_sin = take(rope_bytes);
        let d_lin_sc = take(lin_scratch_bytes);

        unsafe {
            self.backend
                .h2d_copy_sync((d_in) as *mut c_void, bytemuck::cast_slice(&x_bt64_bf16))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_cond) as *mut c_void, bytemuck::cast_slice(&cond_bf16))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_cos) as *mut c_void, bytemuck::cast_slice(&cos_tab))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_sin) as *mut c_void, bytemuck::cast_slice(&sin_tab))
        }?;

        let lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        // Project `d_in [B*T, 64]` -> `d_norm [B*T, 1536]`, then assemble `[prepend(1), x(T)]` per batch item into `d_x`:
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.proj_in,
                w_base,
                d_in as *const c_void,
                d_norm as *mut c_void,
                b * t_len,
                &lscratch,
            )
        }?;
        for bi in 0..b {
            let dst_b = d_x + bi * seq_total * d * 2;
            unsafe {
                self.backend
                    .h2d_copy_sync((dst_b) as *mut c_void, bytemuck::cast_slice(&prepend_bf16))
            }?;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    (dst_b + d * 2) as *mut c_void,
                    (d_norm + bi * t_len * d * 2) as *const c_void,
                    t_len * d * 2,
                    stream,
                )?;
            }
        }

        let _ = self.zero_bias_off;
        let kv_dim = self.cross_kv_heads * self.head_dim;

        for (bi_idx, blk) in self.blocks.iter().enumerate() {
            // Self-attention:
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.pre_norm_w) as *const c_void,
                    w_base.add(blk.pre_norm_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_total) as i64,
                    d as i64,
                    1e-5,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.to_qkv,
                    w_base,
                    d_norm as *const c_void,
                    d_qkv as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            for item_b in 0..b {
                let qkv_b = d_qkv + item_b * seq_total * 3 * d * 2;
                unsafe {
                    dk_qk_rms_rope_split_half_bf16(
                        qkv_b as *mut c_void,
                        (3 * d) as i64,
                        (qkv_b + d * 2) as *mut c_void,
                        (3 * d) as i64,
                        std::ptr::null(),
                        std::ptr::null(),
                        d_cos as *const f32,
                        d_sin as *const f32,
                        seq_total as i64,
                        self.num_heads as i32,
                        self.num_heads as i32,
                        self.head_dim as i32,
                        self.rot_dim as i32,
                        0.0,
                        0,
                        stream,
                    );
                }
            }
            unsafe {
                {
                    let _abg = dinkster_nn::AttentionBlockGuard::new(bi_idx);
                    flash_attn_bf16_pag_aware(
                        d_qkv as *const c_void,
                        (seq_total) * (3 * d),
                        3 * d,
                        (d_qkv + d * 2) as *const c_void,
                        (seq_total) * (3 * d),
                        3 * d,
                        (d_qkv + 2 * d * 2) as *const c_void,
                        (seq_total) * (3 * d),
                        3 * d,
                        d_attn as *mut c_void,
                        b,
                        seq_total,
                        seq_total,
                        self.num_heads,
                        self.num_heads,
                        self.head_dim,
                        false,
                        stream,
                    )
                }?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.to_out,
                    w_base,
                    d_attn as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_norm as *const c_void,
                    (b * seq_total * d) as i64,
                    stream,
                );
            }

            // Cross-attention (24 Q heads, 12 KV heads GQA):
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.cross_norm_w) as *const c_void,
                    w_base.add(blk.cross_norm_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_total) as i64,
                    d as i64,
                    1e-5,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_q,
                    w_base,
                    d_norm as *const c_void,
                    d_qkv as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_kv,
                    w_base,
                    d_cond as *const c_void,
                    d_ckv as *mut c_void,
                    b * s_cond,
                    &lscratch,
                )
            }?;
            unsafe {
                dinkster_kernels::flash_attn_bf16_checked(
                    d_qkv as *const c_void,
                    (seq_total) * (d),
                    d,
                    d_ckv as *const c_void,
                    (s_cond) * (2 * kv_dim),
                    2 * kv_dim,
                    (d_ckv + kv_dim * 2) as *const c_void,
                    (s_cond) * (2 * kv_dim),
                    2 * kv_dim,
                    d_attn as *mut c_void,
                    b,
                    seq_total,
                    s_cond,
                    self.num_heads,
                    self.cross_kv_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_out,
                    w_base,
                    d_attn as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_norm as *const c_void,
                    (b * seq_total * d) as i64,
                    stream,
                );
            }

            // SwiGLU FeedForward (`x, gate = chunk(2); x * SiLU(gate)`):
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.ff_norm_w) as *const c_void,
                    w_base.add(blk.ff_norm_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_total) as i64,
                    d as i64,
                    1e-5,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.ff_in,
                    w_base,
                    d_norm as *const c_void,
                    d_ff_in as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            let ff_half = blk.ff_out.in_features;
            // Stable Audio `GLU(SiLU)` splits `[x, gate] = chunk(2)` and computes `x * SiLU(gate)`.
            unsafe {
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    (d_ff_in + ff_half * 2) as *const c_void,
                    0,
                    (2 * ff_half) as i64,
                    d_ff_swap as *mut c_void,
                    0,
                    (2 * ff_half) as i64,
                    1,
                    (b * seq_total) as i32,
                    (ff_half) as i32,
                    stream,
                );
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    d_ff_in as *const c_void,
                    0,
                    (2 * ff_half) as i64,
                    (d_ff_swap + ff_half * 2) as *mut c_void,
                    0,
                    (2 * ff_half) as i64,
                    1,
                    (b * seq_total) as i32,
                    (ff_half) as i32,
                    stream,
                );
                dk_swiglu_bf16(
                    d_ff_swap as *const c_void,
                    d_ff_mid as *mut c_void,
                    (b * seq_total) as i64,
                    ff_half as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.ff_out,
                    w_base,
                    d_ff_mid as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_total,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_norm as *const c_void,
                    (b * seq_total * d) as i64,
                    stream,
                );
            }
        }

        // Strip prepended token 0 per batch item -> `d_norm [B*T, 1536]` -> unscaled LayerNorm -> `proj_out` -> `d_in [B*T, 64]`:
        for bi in 0..b {
            unsafe {
                dinkster_hal::d2d_copy_async(
                    (d_norm + bi * t_len * d * 2) as *mut c_void,
                    (d_x + (bi * seq_total + 1) * d * 2) as *const c_void,
                    t_len * d * 2,
                    stream,
                )?;
            }
        }
        // Unaffine output LayerNorm (`gamma = 1, beta = 0`) before `project_out`:
        unsafe {
            dk_layer_norm_bf16(
                d_norm as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                d_attn as *mut c_void,
                (b * t_len) as i64,
                d as i64,
                1e-5,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.proj_out,
                w_base,
                d_attn as *const c_void,
                d_in as *mut c_void,
                b * t_len,
                &lscratch,
            )
        }?;

        let mut out_bt64 = vec![bf16::from_f32(0.0); b * t_len * c];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut out_bt64),
                (d_in) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // Residual 1x1 `postprocess_conv` + transpose `[B, T, 64]` -> `[B, 64, T]` F32:
        let mut out_bct = vec![0.0f32; b * c * t_len];
        for bi in 0..b {
            for ti in 0..t_len {
                for oc in 0..c {
                    let mut s = out_bt64[(bi * t_len + ti) * c + oc].to_f32();
                    for ic in 0..c {
                        s += out_bt64[(bi * t_len + ti) * c + ic].to_f32()
                            * self.postprocess_w[oc * c + ic];
                    }
                    out_bct[(bi * c + oc) * t_len + ti] = s;
                }
            }
        }
        Ok(out_bct)
    }
}

impl ParkableStage for StableAudioOpenEngine {
    fn stage_name(&self) -> &str {
        "stable_audio_open"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.weights_vmm, &mut self.host_mirror)?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)
    }
}

// ============================================================================
// 4. AceStepV1Engine (`ACE-Step v1 3.5B` `ACEStepTransformer2DModel`)
// ============================================================================

struct AceV1BlockSpec {
    scale_shift_table: Vec<f32>, // [6, D]
    self_q: LinearSpec,
    self_k: LinearSpec,
    self_v: LinearSpec,
    self_out: LinearSpec,
    cross_q: LinearSpec,
    cross_k: LinearSpec,
    cross_v: LinearSpec,
    cross_out: LinearSpec,
    glu_inv: LinearSpec,
    glu_dep_w: Vec<f32>, // [2*H, 3]
    glu_dep_b: Vec<f32>, // [2*H]
    glu_pnt: LinearSpec,
    hidden_features: usize,
}

pub struct AceStepV1Engine {
    backend: Arc<CudaBackend>,
    pub inner_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub rope_theta: f32,
    early_conv0_w: Vec<f32>, // [2048, 8, 16, 1]
    early_conv0_b: Vec<f32>,
    early_gn_w: Vec<f32>,
    early_gn_b: Vec<f32>,
    early_conv2_w: Vec<f32>, // [2560, 2048]
    early_conv2_b: Vec<f32>,
    ts_l1_w: Vec<f32>,
    ts_l1_b: Vec<f32>,
    ts_l2_w: Vec<f32>,
    ts_l2_b: Vec<f32>,
    t_block_w: Vec<f32>,
    t_block_b: Vec<f32>,
    spk_w: Vec<f32>,
    spk_b: Vec<f32>,
    genre_w: Vec<f32>,
    genre_b: Vec<f32>,
    lyric_proj_w: Vec<f32>,
    lyric_proj_b: Vec<f32>,
    final_table: Vec<f32>, // [2, D]
    final_linear: LinearSpec,
    blocks: Vec<AceV1BlockSpec>,
    weights_vmm: VmmAllocation,
    host_mirror: Option<(PinnedHostBuffer, usize)>,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl AceStepV1Engine {
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn is_ace_v1_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.diffusion_model.proj_in.early_conv_layers.0.weight")
            || st.contains("proj_in.early_conv_layers.0.weight")
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("model.diffusion_model.proj_in.early_conv_layers.0.weight") {
            "model.diffusion_model."
        } else {
            ""
        };
        let inner_dim = st
            .meta(&format!("{pfx}proj_in.early_conv_layers.2.weight"))?
            .shape[0];
        let head_dim = 128usize;
        let num_heads = inner_dim / head_dim;
        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}transformer_blocks.{num_layers}.attn.to_q.weight"
        )) {
            num_layers += 1;
        }

        let early_conv0_w = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.0.weight"))?;
        let early_conv0_b = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.0.bias"))?;
        let early_gn_w = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.1.weight"))?;
        let early_gn_b = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.1.bias"))?;
        let early_conv2_w = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.2.weight"))?;
        let early_conv2_b = st.read_f32_vec(&format!("{pfx}proj_in.early_conv_layers.2.bias"))?;

        let ts_l1_w = st.read_f32_vec(&format!("{pfx}timestep_embedder.linear_1.weight"))?;
        let ts_l1_b = st.read_f32_vec(&format!("{pfx}timestep_embedder.linear_1.bias"))?;
        let ts_l2_w = st.read_f32_vec(&format!("{pfx}timestep_embedder.linear_2.weight"))?;
        let ts_l2_b = st.read_f32_vec(&format!("{pfx}timestep_embedder.linear_2.bias"))?;
        let t_block_w = st.read_f32_vec(&format!("{pfx}t_block.1.weight"))?;
        let t_block_b = st.read_f32_vec(&format!("{pfx}t_block.1.bias"))?;

        let spk_w = st.read_f32_vec(&format!("{pfx}speaker_embedder.weight"))?;
        let spk_b = st.read_f32_vec(&format!("{pfx}speaker_embedder.bias"))?;
        let genre_w = st.read_f32_vec(&format!("{pfx}genre_embedder.weight"))?;
        let genre_b = st.read_f32_vec(&format!("{pfx}genre_embedder.bias"))?;
        let lyric_proj_w = st.read_f32_vec(&format!("{pfx}lyric_proj.weight"))?;
        let lyric_proj_b = st.read_f32_vec(&format!("{pfx}lyric_proj.bias"))?;
        let final_table = st.read_f32_vec(&format!("{pfx}final_layer.scale_shift_table"))?;

        let mut blob = BlobBuilder::with_capacity(4 << 30);
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut blob,
        )?;

        let mut blocks = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let bp = format!("{pfx}transformer_blocks.{li}");
            let scale_shift_table = st.read_f32_vec(&format!("{bp}.scale_shift_table"))?;
            let glu_dep_w = st.read_f32_vec(&format!("{bp}.ff.depth_conv.conv.weight"))?;
            let glu_dep_b = st.read_f32_vec(&format!("{bp}.ff.depth_conv.conv.bias"))?;
            let hidden_features = glu_dep_b.len() / 2;
            blocks.push(AceV1BlockSpec {
                scale_shift_table,
                self_q: pack_linear(st, &format!("{bp}.attn.to_q"), DType::BF16, None, &mut blob)?,
                self_k: pack_linear(st, &format!("{bp}.attn.to_k"), DType::BF16, None, &mut blob)?,
                self_v: pack_linear(st, &format!("{bp}.attn.to_v"), DType::BF16, None, &mut blob)?,
                self_out: pack_linear(
                    st,
                    &format!("{bp}.attn.to_out.0"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_q: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_q"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_k: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_k"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_v: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_v"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_out: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_out.0"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                glu_inv: pack_linear(
                    st,
                    &format!("{bp}.ff.inverted_conv.conv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                glu_dep_w,
                glu_dep_b,
                glu_pnt: pack_linear(
                    st,
                    &format!("{bp}.ff.point_conv.conv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                hidden_features,
            });
        }

        let host_bytes = blob.finish_vec();
        let (vmm, host_mirror, blob_bytes) = upload_blob_with_mirror(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            inner_dim,
            num_heads,
            head_dim,
            num_layers,
            rope_theta: 1_000_000.0,
            early_conv0_w,
            early_conv0_b,
            early_gn_w,
            early_gn_b,
            early_conv2_w,
            early_conv2_b,
            ts_l1_w,
            ts_l1_b,
            ts_l2_w,
            ts_l2_b,
            t_block_w,
            t_block_b,
            spk_w,
            spk_b,
            genre_w,
            genre_b,
            lyric_proj_w,
            lyric_proj_b,
            final_table,
            final_linear,
            blocks,
            weights_vmm: vmm,
            host_mirror,
            blob_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn apply_ace_v1_interleaved_rope_bf16(
        buf: &mut [bf16],
        b: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        let d = heads * head_dim;
        for bi in 0..b {
            for s in 0..seq {
                let c_row = &cos[s * head_dim..(s + 1) * head_dim];
                let s_row = &sin[s * head_dim..(s + 1) * head_dim];
                for h in 0..heads {
                    let base = (bi * seq + s) * d + h * head_dim;
                    for p in 0..(head_dim / 2) {
                        let xr = buf[base + 2 * p].to_f32();
                        let xi = buf[base + 2 * p + 1].to_f32();
                        buf[base + 2 * p] = bf16::from_f32(xr * c_row[2 * p] - xi * s_row[2 * p]);
                        buf[base + 2 * p + 1] =
                            bf16::from_f32(xi * c_row[2 * p + 1] + xr * s_row[2 * p + 1]);
                    }
                }
            }
        }
    }

    /// Runs `ACEStepTransformer2DModel` forward on `[B, 8, 16, T]` at `sigma` in `[0, 1]`.
    pub fn forward_f32(
        &mut self,
        x_b8_16_t: &[f32],
        b: usize,
        t_width: usize,
        sigma: f32,
        cond_ctx_f32: &[f32],
        s_txt: usize,
        ctx_dim: usize,
        speaker_f32: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        if self.weights_vmm.is_unmapped() {
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)?;
        }
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let d = self.inner_dim;

        // 1. PatchEmbed `early_conv_layers`: `[B, 8, 16, T]` -> Conv2d(8->2048, k=(16,1), s=(16,1)) -> GroupNorm(32, 2048) -> Conv2d(2048->D, k=1) -> `[B, T, D]`
        let mid_c = 2048usize;
        let mut mid = vec![0.0f32; b * mid_c * t_width];
        for bi in 0..b {
            for t in 0..t_width {
                for oc in 0..mid_c {
                    let mut s = self.early_conv0_b[oc];
                    for ic in 0..8 {
                        for ky in 0..16 {
                            s += x_b8_16_t[((bi * 8 + ic) * 16 + ky) * t_width + t]
                                * self.early_conv0_w[(oc * 8 + ic) * 16 + ky];
                        }
                    }
                    mid[(bi * mid_c + oc) * t_width + t] = s;
                }
            }
            // GroupNorm(32, 2048, eps=1e-6):
            let c_per_g = mid_c / 32;
            for g in 0..32 {
                let mut mean = 0.0f64;
                let count = (c_per_g * t_width) as f64;
                for ci in 0..c_per_g {
                    let c_idx = g * c_per_g + ci;
                    for t in 0..t_width {
                        mean += mid[(bi * mid_c + c_idx) * t_width + t] as f64;
                    }
                }
                mean /= count;
                let mut var = 0.0f64;
                for ci in 0..c_per_g {
                    let c_idx = g * c_per_g + ci;
                    for t in 0..t_width {
                        let df = mid[(bi * mid_c + c_idx) * t_width + t] as f64 - mean;
                        var += df * df;
                    }
                }
                let inv = (1.0 / (var / count + 1e-6).sqrt()) as f32;
                let mean_f = mean as f32;
                for ci in 0..c_per_g {
                    let c_idx = g * c_per_g + ci;
                    let gw = self.early_gn_w[c_idx];
                    let gb = self.early_gn_b[c_idx];
                    for t in 0..t_width {
                        let idx = (bi * mid_c + c_idx) * t_width + t;
                        mid[idx] = (mid[idx] - mean_f) * inv * gw + gb;
                    }
                }
            }
        }
        let mut x_btd_bf16 = vec![bf16::from_f32(0.0); b * t_width * d];
        for bi in 0..b {
            for t in 0..t_width {
                for oc in 0..d {
                    let mut s = self.early_conv2_b[oc];
                    for ic in 0..mid_c {
                        s += mid[(bi * mid_c + ic) * t_width + t]
                            * self.early_conv2_w[oc * mid_c + ic];
                    }
                    x_btd_bf16[(bi * t_width + t) * d + oc] = bf16::from_f32(s);
                }
            }
        }

        // 2. Conditioning: if `ctx_dim == inner_dim` (`2560`), already pre-encoded; otherwise project via `speaker_embedder(512)` + `genre_embedder(768)` / `lyric_proj(1024)`.
        let (enc_bf16, s_enc) = if ctx_dim == d && s_txt > 0 {
            let b_in = (cond_ctx_f32.len() / (s_txt * d)).max(1);
            let mut v = Vec::with_capacity(b * s_txt * d);
            for bi in 0..b {
                let sb = bi.min(b_in - 1);
                for &val in &cond_ctx_f32[sb * s_txt * d..(sb + 1) * s_txt * d] {
                    v.push(bf16::from_f32(val));
                }
            }
            (v, s_txt)
        } else {
            let spk_in = speaker_f32
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0.0f32; 512]);
            let mut spk_tok = vec![0.0f32; d];
            for o in 0..d {
                let mut s = self.spk_b[o];
                for i in 0..512.min(spk_in.len()) {
                    s += spk_in[i] * self.spk_w[o * 512 + i];
                }
                spk_tok[o] = s;
            }
            let s_t = s_txt.max(1);
            let s_total = 1 + s_t;
            let b_in = if s_txt > 0 && ctx_dim > 0 {
                (cond_ctx_f32.len() / (s_txt * ctx_dim)).max(1)
            } else {
                1
            };
            let mut out_c = vec![bf16::from_f32(0.0); b * s_total * d];
            for bi in 0..b {
                for o in 0..d {
                    out_c[bi * s_total * d + o] = bf16::from_f32(spk_tok[o]);
                }
                let sb = bi.min(b_in - 1);
                for si in 0..s_t {
                    for o in 0..d {
                        let mut s = if ctx_dim == 1024 {
                            self.lyric_proj_b[o]
                        } else {
                            self.genre_b[o]
                        };
                        if s_txt > 0 && ctx_dim > 0 {
                            let src = &cond_ctx_f32
                                [(sb * s_txt + si) * ctx_dim..(sb * s_txt + si + 1) * ctx_dim];
                            if ctx_dim == 1024 {
                                for i in 0..1024 {
                                    s += src[i] * self.lyric_proj_w[o * 1024 + i];
                                }
                            } else {
                                for i in 0..768.min(ctx_dim) {
                                    s += src[i] * self.genre_w[o * 768 + i];
                                }
                            }
                        }
                        out_c[(bi * s_total + 1 + si) * d + o] = bf16::from_f32(s);
                    }
                }
            }
            (out_c, s_total)
        };

        // 3. Timestep embedding (`Timesteps(256, flip_sin_to_cos=True)` on `sigma * 1000.0`):
        let t_val = sigma * 1000.0;
        let mut t_sin = vec![0.0f32; 256];
        for i in 0..128 {
            let freq = (-(10000.0f32.ln()) * (i as f32) / 128.0).exp();
            let ang = t_val * freq;
            t_sin[i] = ang.cos();
            t_sin[128 + i] = ang.sin();
        }
        let mut emb_t = vec![0.0f32; d];
        for o in 0..d {
            let mut s = self.ts_l1_b[o];
            for i in 0..256 {
                s += t_sin[i] * self.ts_l1_w[o * 256 + i];
            }
            emb_t[o] = s / (1.0 + (-s).exp());
        }
        let mut emb_t2 = vec![0.0f32; d];
        for o in 0..d {
            let mut s = self.ts_l2_b[o];
            for i in 0..d {
                s += emb_t[i] * self.ts_l2_w[o * d + i];
            }
            emb_t2[o] = s;
        }
        let mut temb_silu = vec![0.0f32; d];
        for i in 0..d {
            let v = emb_t2[i];
            temb_silu[i] = v / (1.0 + (-v).exp());
        }
        let mut temb_6d = vec![0.0f32; 6 * d];
        for o in 0..(6 * d) {
            let mut s = self.t_block_b[o];
            for i in 0..d {
                s += temb_silu[i] * self.t_block_w[o * d + i];
            }
            temb_6d[o] = s;
        }

        // Qwen2RotaryEmbedding (`emb = cat(freqs, freqs)` `[t_width, head_dim]`):
        let half_hd = self.head_dim / 2;
        let mut rope_cos = vec![0.0f32; t_width * self.head_dim];
        let mut rope_sin = vec![0.0f32; t_width * self.head_dim];
        for pos in 0..t_width {
            for j in 0..half_hd {
                let inv_f = 1.0f32
                    / self
                        .rope_theta
                        .powf((2 * j) as f32 / (self.head_dim as f32));
                let ang = (pos as f32) * inv_f;
                let (c_v, s_v) = (ang.cos(), ang.sin());
                rope_cos[pos * self.head_dim + j] = c_v;
                rope_cos[pos * self.head_dim + half_hd + j] = c_v;
                rope_sin[pos * self.head_dim + j] = s_v;
                rope_sin[pos * self.head_dim + half_hd + j] = s_v;
            }
        }

        let max_hidden_ff = self
            .blocks
            .first()
            .map(|b| b.hidden_features)
            .unwrap_or(6400);
        let align = |n: usize| (n + 255) & !255;
        let x_bytes = align(b * t_width * d * 2);
        let norm_bytes = align(b * t_width * d * 2);
        let q_bytes = align(b * t_width * d * 2);
        let k_bytes = align(b * t_width.max(s_enc) * d * 2);
        let v_bytes = align(b * t_width.max(s_enc) * d * 2);
        let enc_bytes = align(b * s_enc * d * 2);
        let mod_bytes = align(6 * d * 2);
        let ff2_bytes = align(b * t_width * 2 * max_hidden_ff * 2);
        let ff1_bytes = align(b * t_width * max_hidden_ff * 2);
        let lin_sc_bytes = align(b * t_width * 2 * max_hidden_ff * 2 + 16 * 1024 * 1024);
        let needed = x_bytes
            + norm_bytes
            + q_bytes
            + k_bytes
            + v_bytes
            + enc_bytes
            + mod_bytes
            + ff2_bytes
            + ff1_bytes
            + lin_sc_bytes;
        if self.scratch_cap < needed || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.scratch_cap = needed;
        }
        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
        let mut cur = s_base;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_x = take(x_bytes);
        let d_norm = take(norm_bytes);
        let d_q = take(q_bytes);
        let d_k = take(k_bytes);
        let d_v = take(v_bytes);
        let d_enc = take(enc_bytes);
        let d_mod = take(mod_bytes);
        let d_ff2 = take(ff2_bytes);
        let d_ff1 = take(ff1_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&x_btd_bf16))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_enc) as *mut c_void, bytemuck::cast_slice(&enc_bf16))
        }?;

        let lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        let mut host_q = vec![bf16::from_f32(0.0); b * t_width * d];
        let mut host_k = vec![bf16::from_f32(0.0); b * t_width * d];
        let mut host_ff2 = vec![bf16::from_f32(0.0); b * t_width * 2 * max_hidden_ff];
        let mut host_ff1 = vec![bf16::from_f32(0.0); b * t_width * max_hidden_ff];

        for blk in &self.blocks {
            let mod_bf16: Vec<bf16> = (0..6 * d)
                .map(|i| bf16::from_f32(blk.scale_shift_table[i] + temb_6d[i]))
                .collect();
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&mod_bf16))
            }?;
            let shift_msa = d_mod as *const c_void;
            let scale_msa = (d_mod + d * 2) as *const c_void;
            let gate_msa = (d_mod + 2 * d * 2) as *const c_void;
            let shift_mlp = (d_mod + 3 * d * 2) as *const c_void;
            let scale_mlp = (d_mod + 4 * d * 2) as *const c_void;
            let gate_mlp = (d_mod + 5 * d * 2) as *const c_void;

            unsafe {
                exec_rms_adaln_sana_bf16(
                    d_x as *const c_void,
                    scale_msa,
                    shift_msa,
                    0,
                    d_norm as *mut c_void,
                    d_ff1 as *mut c_void,
                    b,
                    t_width,
                    d,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_q,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_k,
                    w_base,
                    d_norm as *const c_void,
                    d_k as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_v,
                    w_base,
                    d_norm as *const c_void,
                    d_v as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;

            // Apply ACE-Step v1 interleaved Qwen2 RoPE to Q and K before ReLU linear attention:
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut host_q),
                    (d_q) as *const c_void,
                )
            }?;
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut host_k),
                    (d_k) as *const c_void,
                )
            }?;
            self.backend.sync_compute()?;
            Self::apply_ace_v1_interleaved_rope_bf16(
                &mut host_q,
                b,
                t_width,
                self.num_heads,
                self.head_dim,
                &rope_cos,
                &rope_sin,
            );
            Self::apply_ace_v1_interleaved_rope_bf16(
                &mut host_k,
                b,
                t_width,
                self.num_heads,
                self.head_dim,
                &rope_cos,
                &rope_sin,
            );
            unsafe {
                self.backend
                    .h2d_copy_sync((d_q) as *mut c_void, bytemuck::cast_slice(&host_q))
            }?;
            unsafe {
                self.backend
                    .h2d_copy_sync((d_k) as *mut c_void, bytemuck::cast_slice(&host_k))
            }?;

            unsafe {
                exec_lite_linear_attn_bf16(
                    &self.backend,
                    d_q as *const c_void,
                    d_k as *const c_void,
                    d_v as *const c_void,
                    d_norm as *mut c_void,
                    b,
                    t_width,
                    self.num_heads,
                    self.head_dim,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        (d_x + bi * t_width * d * 2) as *mut c_void,
                        (d_q + bi * t_width * d * 2) as *const c_void,
                        ((t_width) * (d)) as i64,
                        (d) as i64,
                        gate_msa,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (t_width) as i32,
                        (d) as i32,
                        stream,
                    );
                }
            }

            // Cross-attention (`CustomerAttnProcessor2_0`: unnormed `hidden_states`, RoPE applied to `query`!):
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_q,
                    w_base,
                    d_x as *const c_void,
                    d_q as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut host_q),
                    (d_q) as *const c_void,
                )
            }?;
            self.backend.sync_compute()?;
            Self::apply_ace_v1_interleaved_rope_bf16(
                &mut host_q,
                b,
                t_width,
                self.num_heads,
                self.head_dim,
                &rope_cos,
                &rope_sin,
            );
            unsafe {
                self.backend
                    .h2d_copy_sync((d_q) as *mut c_void, bytemuck::cast_slice(&host_q))
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_k,
                    w_base,
                    d_enc as *const c_void,
                    d_k as *mut c_void,
                    b * s_enc,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_v,
                    w_base,
                    d_enc as *const c_void,
                    d_v as *mut c_void,
                    b * s_enc,
                    &lscratch,
                )
            }?;
            unsafe {
                dinkster_kernels::flash_attn_bf16_checked(
                    d_q as *const c_void,
                    (t_width) * (d),
                    d,
                    d_k as *const c_void,
                    (s_enc) * (d),
                    d,
                    d_v as *const c_void,
                    (s_enc) * (d),
                    d,
                    d_norm as *mut c_void,
                    b,
                    t_width,
                    s_enc,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * t_width * d) as i64,
                    stream,
                );
            }

            // 1D GLUMBConv FFN:
            unsafe {
                exec_rms_adaln_sana_bf16(
                    d_x as *const c_void,
                    scale_mlp,
                    shift_mlp,
                    0,
                    d_norm as *mut c_void,
                    d_ff1 as *mut c_void,
                    b,
                    t_width,
                    d,
                    1e-6,
                    stream,
                );
            }
            let h_ff = blk.hidden_features;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.glu_inv,
                    w_base,
                    d_norm as *const c_void,
                    d_ff2 as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_silu_bf16(
                    d_ff2 as *const c_void,
                    d_ff2 as *mut c_void,
                    (b * t_width * 2 * h_ff) as i64,
                    stream,
                );
            }
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut host_ff2[..b * t_width * 2 * h_ff]),
                    (d_ff2) as *const c_void,
                )
            }?;
            self.backend.sync_compute()?;
            for bi in 0..b {
                for t in 0..t_width {
                    for ci in 0..h_ff {
                        let mut u = blk.glu_dep_b[ci];
                        let mut g = blk.glu_dep_b[h_ff + ci];
                        for k in 0..3usize {
                            let it = t as isize + k as isize - 1;
                            if it >= 0 && it < t_width as isize {
                                let base = (bi * t_width + it as usize) * 2 * h_ff;
                                u += host_ff2[base + ci].to_f32() * blk.glu_dep_w[ci * 3 + k];
                                g += host_ff2[base + h_ff + ci].to_f32()
                                    * blk.glu_dep_w[(h_ff + ci) * 3 + k];
                            }
                        }
                        let sg = g / (1.0 + (-g).exp());
                        host_ff1[(bi * t_width + t) * h_ff + ci] = bf16::from_f32(u * sg);
                    }
                }
            }
            unsafe {
                self.backend.h2d_copy_sync(
                    (d_ff1) as *mut c_void,
                    bytemuck::cast_slice(&host_ff1[..b * t_width * h_ff]),
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.glu_pnt,
                    w_base,
                    d_ff1 as *const c_void,
                    d_q as *mut c_void,
                    b * t_width,
                    &lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        (d_x + bi * t_width * d * 2) as *mut c_void,
                        (d_q + bi * t_width * d * 2) as *const c_void,
                        ((t_width) * (d)) as i64,
                        (d) as i64,
                        gate_mlp,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (t_width) as i32,
                        (d) as i32,
                        stream,
                    );
                }
            }
        }

        // T2IFinalLayer (`scale_shift_table [2, D] + embedded_timestep`, `norm_final`, `linear -> 128`, unpatchify `[B, 8, 16, T]`):
        let final_mod: Vec<bf16> = (0..2 * d)
            .map(|i| bf16::from_f32(self.final_table[i] + emb_t2[i % d]))
            .collect();
        unsafe {
            self.backend
                .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&final_mod))
        }?;
        unsafe {
            exec_rms_adaln_sana_bf16(
                d_x as *const c_void,
                (d_mod + d * 2) as *const c_void,
                d_mod as *const c_void,
                0,
                d_norm as *mut c_void,
                d_ff1 as *mut c_void,
                b,
                t_width,
                d,
                1e-6,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.final_linear,
                w_base,
                d_norm as *const c_void,
                d_q as *mut c_void,
                b * t_width,
                &lscratch,
            )
        }?;
        let mut raw_128 = vec![bf16::from_f32(0.0); b * t_width * 128];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut raw_128),
                (d_q) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // Unpatchify: `[B, 1, T, 16, 1, 8]` einsum("nhwpqc->nchpwq") -> `[B, 8, 16, T]`:
        let mut out = vec![0.0f32; b * 8 * 16 * t_width];
        for bi in 0..b {
            for t in 0..t_width {
                for p in 0..16 {
                    for c in 0..8 {
                        out[((bi * 8 + c) * 16 + p) * t_width + t] =
                            raw_128[(bi * t_width + t) * 128 + p * 8 + c].to_f32();
                    }
                }
            }
        }
        Ok(out)
    }
}

impl ParkableStage for AceStepV1Engine {
    fn stage_name(&self) -> &str {
        "ace_step_v1"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.weights_vmm, &mut self.host_mirror)?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)
    }
}

// ============================================================================
// 5. AceStepV15Engine (`ACE-Step v1.5` 2B & XL `AceStepConditionGenerationModel`)
// ============================================================================

struct Ace15GqaLayer {
    in_norm_w: usize,
    q_proj: LinearSpec,
    k_proj: LinearSpec,
    v_proj: LinearSpec,
    o_proj: LinearSpec,
    q_norm_w: usize,
    k_norm_w: usize,
    post_norm_w: usize,
    gate_proj: LinearSpec,
    up_proj: LinearSpec,
    down_proj: LinearSpec,
    sliding_window: Option<usize>,
}

struct Ace15DitLayer {
    scale_shift_table: Vec<f32>, // [6, D]
    self_attn: Ace15GqaLayer,
    cross_norm_w: usize,
    cross_q: LinearSpec,
    cross_k: LinearSpec,
    cross_v: LinearSpec,
    cross_o: LinearSpec,
    cross_q_norm_w: usize,
    cross_k_norm_w: usize,
}

pub struct AceStepV15Engine {
    backend: Arc<CudaBackend>,
    pub hidden_size: usize,
    pub enc_hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub enc_num_heads: usize,
    pub enc_num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    text_proj_w: Vec<f32>, // [enc_hidden_size, text_dim]
    text_in_dim: usize,
    lyric_embed_w: Vec<f32>,
    lyric_embed_b: Vec<f32>,
    lyric_layers: Vec<Ace15GqaLayer>,
    lyric_norm_w: usize,
    timbre_embed_w: Vec<f32>,
    timbre_embed_b: Vec<f32>,
    timbre_special_tok: Vec<f32>,
    timbre_layers: Vec<Ace15GqaLayer>,
    timbre_norm_w: usize,
    tok_acoustic_w: Vec<f32>,
    tok_acoustic_b: Vec<f32>,
    tok_pool_embed: LinearSpec,
    tok_pool_special: Vec<f32>,
    tok_pool_layers: Vec<Ace15GqaLayer>,
    tok_pool_norm_w: usize,
    fsq_in_w: Vec<f32>,
    fsq_in_b: Vec<f32>,
    fsq_out_w: Vec<f32>,
    fsq_out_b: Vec<f32>,
    detok_embed: LinearSpec,
    detok_special: Vec<f32>, // [5, enc_hidden]
    detok_layers: Vec<Ace15GqaLayer>,
    detok_norm_w: usize,
    detok_out_w: Vec<f32>,
    detok_out_b: Vec<f32>,
    null_cond_emb: Vec<f32>,
    proj_in_w: Vec<f32>, // [D, 192, 2]
    proj_in_b: Vec<f32>,
    proj_out_w: Vec<f32>, // [D, 64, 2]
    proj_out_b: Vec<f32>,
    time_l1_w: Vec<f32>,
    time_l1_b: Vec<f32>,
    time_l2_w: Vec<f32>,
    time_l2_b: Vec<f32>,
    time_proj_w: Vec<f32>,
    time_proj_b: Vec<f32>,
    time_r_l1_w: Vec<f32>,
    time_r_l1_b: Vec<f32>,
    time_r_l2_w: Vec<f32>,
    time_r_l2_b: Vec<f32>,
    time_r_proj_w: Vec<f32>,
    time_r_proj_b: Vec<f32>,
    cond_embedder: LinearSpec,
    dit_layers: Vec<Ace15DitLayer>,
    norm_out_w: usize,
    out_scale_shift: Vec<f32>, // [2, D]
    ones_head_w: usize,
    weights_vmm: VmmAllocation,
    host_mirror: Option<(PinnedHostBuffer, usize)>,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl AceStepV15Engine {
    pub fn is_ace_v15_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.diffusion_model.decoder.proj_in.1.weight")
            || st.contains("decoder.proj_in.1.weight")
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn text_in_dim(&self) -> usize {
        self.text_in_dim
    }

    fn pack_rms_bf16(st: &SafetensorsFile, key: &str, blob: &mut BlobBuilder) -> Result<usize> {
        let v: Vec<bf16> = st
            .read_f32_vec(key)?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Ok(blob.push_pod(&v))
    }

    fn pack_gqa_layer(
        st: &SafetensorsFile,
        lp: &str,
        norm1_key: &str,
        norm2_key: &str,
        sliding_window: Option<usize>,
        blob: &mut BlobBuilder,
    ) -> Result<Ace15GqaLayer> {
        Ok(Ace15GqaLayer {
            in_norm_w: Self::pack_rms_bf16(st, &format!("{lp}.{norm1_key}.weight"), blob)?,
            q_proj: pack_linear(
                st,
                &format!("{lp}.self_attn.q_proj"),
                DType::BF16,
                None,
                blob,
            )?,
            k_proj: pack_linear(
                st,
                &format!("{lp}.self_attn.k_proj"),
                DType::BF16,
                None,
                blob,
            )?,
            v_proj: pack_linear(
                st,
                &format!("{lp}.self_attn.v_proj"),
                DType::BF16,
                None,
                blob,
            )?,
            o_proj: pack_linear(
                st,
                &format!("{lp}.self_attn.o_proj"),
                DType::BF16,
                None,
                blob,
            )?,
            q_norm_w: Self::pack_rms_bf16(st, &format!("{lp}.self_attn.q_norm.weight"), blob)?,
            k_norm_w: Self::pack_rms_bf16(st, &format!("{lp}.self_attn.k_norm.weight"), blob)?,
            post_norm_w: Self::pack_rms_bf16(st, &format!("{lp}.{norm2_key}.weight"), blob)?,
            gate_proj: pack_linear(st, &format!("{lp}.mlp.gate_proj"), DType::BF16, None, blob)?,
            up_proj: pack_linear(st, &format!("{lp}.mlp.up_proj"), DType::BF16, None, blob)?,
            down_proj: pack_linear(st, &format!("{lp}.mlp.down_proj"), DType::BF16, None, blob)?,
            sliding_window,
        })
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("model.diffusion_model.decoder.proj_in.1.weight") {
            "model.diffusion_model."
        } else {
            ""
        };
        let proj_in_sh = &st.meta(&format!("{pfx}decoder.proj_in.1.weight"))?.shape;
        let hidden_size = proj_in_sh[0];
        let head_dim = 128usize;
        let num_heads = st
            .meta(&format!("{pfx}decoder.layers.0.self_attn.q_proj.weight"))?
            .shape[0]
            / head_dim;
        let num_kv_heads = st
            .meta(&format!("{pfx}decoder.layers.0.self_attn.k_proj.weight"))?
            .shape[0]
            / head_dim;
        let intermediate_size = st
            .meta(&format!("{pfx}decoder.layers.0.mlp.gate_proj.weight"))?
            .shape[0];
        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}decoder.layers.{num_layers}.self_attn.q_proj.weight"
        )) {
            num_layers += 1;
        }

        let tp_sh = &st
            .meta(&format!("{pfx}encoder.text_projector.weight"))?
            .shape;
        let enc_hidden_size = tp_sh[0];
        let text_in_dim = tp_sh[1];
        let enc_num_heads = st
            .meta(&format!(
                "{pfx}encoder.lyric_encoder.layers.0.self_attn.q_proj.weight"
            ))?
            .shape[0]
            / head_dim;
        let enc_num_kv_heads = st
            .meta(&format!(
                "{pfx}encoder.lyric_encoder.layers.0.self_attn.k_proj.weight"
            ))?
            .shape[0]
            / head_dim;

        let mut blob = BlobBuilder::with_capacity(4 << 30);
        let ones_bf16 = vec![bf16::from_f32(1.0); head_dim];
        let ones_head_w = blob.push_pod(&ones_bf16);

        let text_proj_w = st.read_f32_vec(&format!("{pfx}encoder.text_projector.weight"))?;
        let lyric_embed_w =
            st.read_f32_vec(&format!("{pfx}encoder.lyric_encoder.embed_tokens.weight"))?;
        let lyric_embed_b =
            st.read_f32_vec(&format!("{pfx}encoder.lyric_encoder.embed_tokens.bias"))?;
        let mut lyric_layers = Vec::new();
        let mut li = 0usize;
        while st.contains(&format!(
            "{pfx}encoder.lyric_encoder.layers.{li}.self_attn.q_proj.weight"
        )) {
            lyric_layers.push(Self::pack_gqa_layer(
                st,
                &format!("{pfx}encoder.lyric_encoder.layers.{li}"),
                "input_layernorm",
                "post_attention_layernorm",
                if li % 2 == 0 { Some(128) } else { None },
                &mut blob,
            )?);
            li += 1;
        }
        let lyric_norm_w = Self::pack_rms_bf16(
            st,
            &format!("{pfx}encoder.lyric_encoder.norm.weight"),
            &mut blob,
        )?;

        let timbre_embed_w =
            st.read_f32_vec(&format!("{pfx}encoder.timbre_encoder.embed_tokens.weight"))?;
        let timbre_embed_b =
            st.read_f32_vec(&format!("{pfx}encoder.timbre_encoder.embed_tokens.bias"))?;
        let timbre_special_tok =
            st.read_f32_vec(&format!("{pfx}encoder.timbre_encoder.special_token"))?;
        let mut timbre_layers = Vec::new();
        let mut ti = 0usize;
        while st.contains(&format!(
            "{pfx}encoder.timbre_encoder.layers.{ti}.self_attn.q_proj.weight"
        )) {
            timbre_layers.push(Self::pack_gqa_layer(
                st,
                &format!("{pfx}encoder.timbre_encoder.layers.{ti}"),
                "input_layernorm",
                "post_attention_layernorm",
                if ti % 2 == 0 { Some(128) } else { None },
                &mut blob,
            )?);
            ti += 1;
        }
        let timbre_norm_w = Self::pack_rms_bf16(
            st,
            &format!("{pfx}encoder.timbre_encoder.norm.weight"),
            &mut blob,
        )?;

        let tok_acoustic_w =
            st.read_f32_vec(&format!("{pfx}tokenizer.audio_acoustic_proj.weight"))?;
        let tok_acoustic_b =
            st.read_f32_vec(&format!("{pfx}tokenizer.audio_acoustic_proj.bias"))?;
        let tok_pool_embed = pack_linear(
            st,
            &format!("{pfx}tokenizer.attention_pooler.embed_tokens"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let tok_pool_special =
            st.read_f32_vec(&format!("{pfx}tokenizer.attention_pooler.special_token"))?;
        let mut tok_pool_layers = Vec::new();
        let mut pi = 0usize;
        while st.contains(&format!(
            "{pfx}tokenizer.attention_pooler.layers.{pi}.self_attn.q_proj.weight"
        )) {
            tok_pool_layers.push(Self::pack_gqa_layer(
                st,
                &format!("{pfx}tokenizer.attention_pooler.layers.{pi}"),
                "input_layernorm",
                "post_attention_layernorm",
                None,
                &mut blob,
            )?);
            pi += 1;
        }
        let tok_pool_norm_w = Self::pack_rms_bf16(
            st,
            &format!("{pfx}tokenizer.attention_pooler.norm.weight"),
            &mut blob,
        )?;
        let fsq_pfx = if st.contains(&format!("{pfx}tokenizer.quantizer.project_in.weight")) {
            format!("{pfx}tokenizer.quantizer")
        } else {
            format!("{pfx}tokenizer.quantizer.layers.0")
        };
        let fsq_in_w = st.read_f32_vec(&format!("{fsq_pfx}.project_in.weight"))?;
        let fsq_in_b = st.read_f32_vec(&format!("{fsq_pfx}.project_in.bias"))?;
        let fsq_out_w = st.read_f32_vec(&format!("{fsq_pfx}.project_out.weight"))?;
        let fsq_out_b = st.read_f32_vec(&format!("{fsq_pfx}.project_out.bias"))?;

        let detok_embed = pack_linear(
            st,
            &format!("{pfx}detokenizer.embed_tokens"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let detok_special = st.read_f32_vec(&format!("{pfx}detokenizer.special_tokens"))?;
        let mut detok_layers = Vec::new();
        let mut di = 0usize;
        while st.contains(&format!(
            "{pfx}detokenizer.layers.{di}.self_attn.q_proj.weight"
        )) {
            detok_layers.push(Self::pack_gqa_layer(
                st,
                &format!("{pfx}detokenizer.layers.{di}"),
                "input_layernorm",
                "post_attention_layernorm",
                None,
                &mut blob,
            )?);
            di += 1;
        }
        let detok_norm_w =
            Self::pack_rms_bf16(st, &format!("{pfx}detokenizer.norm.weight"), &mut blob)?;
        let detok_out_w = st.read_f32_vec(&format!("{pfx}detokenizer.proj_out.weight"))?;
        let detok_out_b = st.read_f32_vec(&format!("{pfx}detokenizer.proj_out.bias"))?;
        let null_cond_emb = st.read_f32_vec(&format!("{pfx}null_condition_emb"))?;

        let proj_in_w = st.read_f32_vec(&format!("{pfx}decoder.proj_in.1.weight"))?;
        let proj_in_b = st.read_f32_vec(&format!("{pfx}decoder.proj_in.1.bias"))?;
        let proj_out_w = st.read_f32_vec(&format!("{pfx}decoder.proj_out.1.weight"))?;
        let proj_out_b = st.read_f32_vec(&format!("{pfx}decoder.proj_out.1.bias"))?;

        let time_l1_w = st.read_f32_vec(&format!("{pfx}decoder.time_embed.linear_1.weight"))?;
        let time_l1_b = st.read_f32_vec(&format!("{pfx}decoder.time_embed.linear_1.bias"))?;
        let time_l2_w = st.read_f32_vec(&format!("{pfx}decoder.time_embed.linear_2.weight"))?;
        let time_l2_b = st.read_f32_vec(&format!("{pfx}decoder.time_embed.linear_2.bias"))?;
        let time_proj_w = st.read_f32_vec(&format!("{pfx}decoder.time_embed.time_proj.weight"))?;
        let time_proj_b = st.read_f32_vec(&format!("{pfx}decoder.time_embed.time_proj.bias"))?;

        let time_r_l1_w = st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.linear_1.weight"))?;
        let time_r_l1_b = st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.linear_1.bias"))?;
        let time_r_l2_w = st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.linear_2.weight"))?;
        let time_r_l2_b = st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.linear_2.bias"))?;
        let time_r_proj_w =
            st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.time_proj.weight"))?;
        let time_r_proj_b =
            st.read_f32_vec(&format!("{pfx}decoder.time_embed_r.time_proj.bias"))?;

        let cond_embedder = pack_linear(
            st,
            &format!("{pfx}decoder.condition_embedder"),
            DType::BF16,
            None,
            &mut blob,
        )?;

        let mut dit_layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let lp = format!("{pfx}decoder.layers.{li}");
            let self_attn = Self::pack_gqa_layer(
                st,
                &lp,
                "self_attn_norm",
                "mlp_norm",
                if li % 2 == 0 { Some(128) } else { None },
                &mut blob,
            )?;
            dit_layers.push(Ace15DitLayer {
                scale_shift_table: st.read_f32_vec(&format!("{lp}.scale_shift_table"))?,
                self_attn,
                cross_norm_w: Self::pack_rms_bf16(
                    st,
                    &format!("{lp}.cross_attn_norm.weight"),
                    &mut blob,
                )?,
                cross_q: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.q_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_k: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.k_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_v: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.v_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_o: pack_linear(
                    st,
                    &format!("{lp}.cross_attn.o_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_q_norm_w: Self::pack_rms_bf16(
                    st,
                    &format!("{lp}.cross_attn.q_norm.weight"),
                    &mut blob,
                )?,
                cross_k_norm_w: Self::pack_rms_bf16(
                    st,
                    &format!("{lp}.cross_attn.k_norm.weight"),
                    &mut blob,
                )?,
            });
        }
        let norm_out_w =
            Self::pack_rms_bf16(st, &format!("{pfx}decoder.norm_out.weight"), &mut blob)?;
        let out_scale_shift = st.read_f32_vec(&format!("{pfx}decoder.scale_shift_table"))?;

        let host_bytes = blob.finish_vec();
        let (vmm, host_mirror, blob_bytes) = upload_blob_with_mirror(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            hidden_size,
            enc_hidden_size,
            num_heads,
            num_kv_heads,
            enc_num_heads,
            enc_num_kv_heads,
            head_dim,
            intermediate_size,
            num_layers,
            text_proj_w,
            text_in_dim,
            lyric_embed_w,
            lyric_embed_b,
            lyric_layers,
            lyric_norm_w,
            timbre_embed_w,
            timbre_embed_b,
            timbre_special_tok,
            timbre_layers,
            timbre_norm_w,
            tok_acoustic_w,
            tok_acoustic_b,
            tok_pool_embed,
            tok_pool_special,
            tok_pool_layers,
            tok_pool_norm_w,
            fsq_in_w,
            fsq_in_b,
            fsq_out_w,
            fsq_out_b,
            detok_embed,
            detok_special,
            detok_layers,
            detok_norm_w,
            detok_out_w,
            detok_out_b,
            null_cond_emb,
            proj_in_w,
            proj_in_b,
            proj_out_w,
            proj_out_b,
            time_l1_w,
            time_l1_b,
            time_l2_w,
            time_l2_b,
            time_proj_w,
            time_proj_b,
            time_r_l1_w,
            time_r_l1_b,
            time_r_l2_w,
            time_r_l2_b,
            time_r_proj_w,
            time_r_proj_b,
            cond_embedder,
            dit_layers,
            norm_out_w,
            out_scale_shift,
            ones_head_w,
            weights_vmm: vmm,
            host_mirror,
            blob_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn eval_ace15_timestep(
        t_val: f32,
        l1_w: &[f32],
        l1_b: &[f32],
        l2_w: &[f32],
        l2_b: &[f32],
        p_w: &[f32],
        p_b: &[f32],
        d: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        // `get_timestep_embedding`: scale=1000.0, max_period=10000, `[cos, sin]`
        let scaled = t_val * 1000.0;
        let mut t_emb = vec![0.0f32; 256];
        for i in 0..128 {
            let freq = (-(10000.0f32.ln()) * (i as f32) / 128.0).exp();
            let ang = scaled * freq;
            t_emb[i] = ang.cos();
            t_emb[128 + i] = ang.sin();
        }
        let mut h1 = vec![0.0f32; d];
        for o in 0..d {
            let mut s = l1_b[o];
            for i in 0..256 {
                s += t_emb[i] * l1_w[o * 256 + i];
            }
            h1[o] = s / (1.0 + (-s).exp());
        }
        let mut temb = vec![0.0f32; d];
        let mut silu_temb = vec![0.0f32; d];
        for o in 0..d {
            let mut s = l2_b[o];
            for i in 0..d {
                s += h1[i] * l2_w[o * d + i];
            }
            temb[o] = s;
            silu_temb[o] = s / (1.0 + (-s).exp());
        }
        let mut proj = vec![0.0f32; 6 * d];
        for o in 0..(6 * d) {
            let mut s = p_b[o];
            for i in 0..d {
                s += silu_temb[i] * p_w[o * d + i];
            }
            proj[o] = s;
        }
        (temb, proj)
    }

    fn build_rope_tables(seq_len: usize, head_dim: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; seq_len * half];
        let mut sin = vec![0.0f32; seq_len * half];
        for s in 0..seq_len {
            for j in 0..half {
                let inv_f = 1.0f32 / base.powf((2 * j) as f32 / (head_dim as f32));
                let ang = (s as f32) * inv_f;
                cos[s * half + j] = ang.cos();
                sin[s * half + j] = ang.sin();
            }
        }
        (cos, sin)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_unmodulated_gqa_stack(
        backend: &Arc<CudaBackend>,
        layers: &[Ace15GqaLayer],
        final_norm_w: usize,
        w_base: *const u8,
        d_x: usize,
        d_norm: usize,
        d_q: usize,
        d_k: usize,
        d_v: usize,
        d_k_exp: usize,
        d_v_exp: usize,
        d_ff_gate_up: usize,
        d_ff_mid: usize,
        d_cos: usize,
        d_sin: usize,
        d_slide_bias: Option<usize>,
        b: usize,
        seq: usize,
        dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        lscratch: &mut LinearScratch,
    ) -> Result<()> {
        let stream = backend.compute_stream() as *mut c_void;
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let gqa_rep = n_heads / n_kv_heads;
        for (li, lyr) in layers.iter().enumerate() {
            unsafe {
                dk_rms_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(lyr.in_norm_w) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq) as i64,
                    dim as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.q_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.k_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_k as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.v_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_v as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dk_qk_rms_rope_split_half_bf16(
                        (d_q + bi * seq * q_dim * 2) as *mut c_void,
                        q_dim as i64,
                        (d_k + bi * seq * kv_dim * 2) as *mut c_void,
                        kv_dim as i64,
                        w_base.add(lyr.q_norm_w) as *const c_void,
                        w_base.add(lyr.k_norm_w) as *const c_void,
                        d_cos as *const f32,
                        d_sin as *const f32,
                        seq as i64,
                        n_heads as i32,
                        n_kv_heads as i32,
                        head_dim as i32,
                        head_dim as i32,
                        1e-6,
                        0,
                        stream,
                    );
                }
            }
            if let (Some(_win), Some(bias_ptr)) = (lyr.sliding_window, d_slide_bias) {
                if seq > 128 {
                    // Expand KV heads -> Q heads (`gqa_rep`) for `dk_masked_biased_sdpa_bf16`:
                    for kv_h in 0..n_kv_heads {
                        for r in 0..gqa_rep {
                            let q_h = kv_h * gqa_rep + r;
                            unsafe {
                                dinkster_kernels::dk_copy_2d_strided_bf16(
                                    (d_k + kv_h * head_dim * 2) as *const c_void,
                                    0,
                                    kv_dim as i64,
                                    (d_k_exp + q_h * head_dim * 2) as *mut c_void,
                                    0,
                                    q_dim as i64,
                                    1,
                                    (b * seq) as i32,
                                    (head_dim) as i32,
                                    stream,
                                );
                                dinkster_kernels::dk_copy_2d_strided_bf16(
                                    (d_v + kv_h * head_dim * 2) as *const c_void,
                                    0,
                                    kv_dim as i64,
                                    (d_v_exp + q_h * head_dim * 2) as *mut c_void,
                                    0,
                                    q_dim as i64,
                                    1,
                                    (b * seq) as i32,
                                    (head_dim) as i32,
                                    stream,
                                );
                            }
                        }
                    }
                    unsafe {
                        dk_masked_biased_sdpa_bf16(
                            d_q as *const c_void,
                            q_dim as i64,
                            d_k_exp as *const c_void,
                            q_dim as i64,
                            d_v_exp as *const c_void,
                            q_dim as i64,
                            bias_ptr as *const f32,
                            1,
                            std::ptr::null(),
                            d_norm as *mut c_void,
                            b as i32,
                            seq as i32,
                            n_heads as i32,
                            head_dim as i32,
                            1.0 / (head_dim as f32).sqrt(),
                            0,
                            stream,
                        );
                    }
                } else {
                    unsafe {
                        {
                            let _abg = dinkster_nn::AttentionBlockGuard::new(li);
                            flash_attn_bf16_pag_aware(
                                d_q as *const c_void,
                                (seq) * (q_dim),
                                q_dim,
                                d_k as *const c_void,
                                (seq) * (kv_dim),
                                kv_dim,
                                d_v as *const c_void,
                                (seq) * (kv_dim),
                                kv_dim,
                                d_norm as *mut c_void,
                                b,
                                seq,
                                seq,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                false,
                                stream,
                            )
                        }?;
                    }
                }
            } else {
                unsafe {
                    {
                        let _abg = dinkster_nn::AttentionBlockGuard::new(li);
                        flash_attn_bf16_pag_aware(
                            d_q as *const c_void,
                            (seq) * (q_dim),
                            q_dim,
                            d_k as *const c_void,
                            (seq) * (kv_dim),
                            kv_dim,
                            d_v as *const c_void,
                            (seq) * (kv_dim),
                            kv_dim,
                            d_norm as *mut c_void,
                            b,
                            seq,
                            seq,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            false,
                            stream,
                        )
                    }?;
                }
            }
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.o_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq * dim) as i64,
                    stream,
                );
                dk_rms_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(lyr.post_norm_w) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq) as i64,
                    dim as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
            let inter = lyr.gate_proj.out_features;
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.gate_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_ff_mid as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.up_proj,
                    w_base,
                    d_norm as *const c_void,
                    (d_ff_mid + b * seq * inter * 2) as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            // Interleave `[gate, up]` rows into `d_ff_gate_up [B*seq, 2*inter]` for `dk_swiglu_bf16`:
            unsafe {
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    d_ff_mid as *const c_void,
                    0,
                    inter as i64,
                    d_ff_gate_up as *mut c_void,
                    0,
                    (2 * inter) as i64,
                    1,
                    (b * seq) as i32,
                    (inter) as i32,
                    stream,
                );
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    (d_ff_mid + b * seq * inter * 2) as *const c_void,
                    0,
                    inter as i64,
                    (d_ff_gate_up + inter * 2) as *mut c_void,
                    0,
                    (2 * inter) as i64,
                    1,
                    (b * seq) as i32,
                    (inter) as i32,
                    stream,
                );
                dk_swiglu_bf16(
                    d_ff_gate_up as *const c_void,
                    d_ff_mid as *mut c_void,
                    (b * seq) as i64,
                    inter as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    backend,
                    &lyr.down_proj,
                    w_base,
                    d_ff_mid as *const c_void,
                    d_q as *mut c_void,
                    b * seq,
                    lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq * dim) as i64,
                    stream,
                );
            }
        }
        unsafe {
            dk_rms_norm_bf16(
                d_x as *const c_void,
                w_base.add(final_norm_w) as *const c_void,
                d_x as *mut c_void,
                (b * seq) as i64,
                dim as i64,
                1e-6,
                0,
                stream,
            );
        }
        Ok(())
    }

    /// Runs `AceStepConditionGenerationModel` on `[B, 64, T]` at `sigma` in `[0, 1]`.
    pub fn forward_f32(
        &mut self,
        x_b64t: &[f32],
        b: usize,
        t_len: usize,
        sigma: f32,
        text_ctx_f32: &[f32],
        s_txt: usize,
        ctx_dim: usize,
        lyric_f32: Option<(&[f32], usize)>,
        refer_audio_b64t: Option<(&[f32], usize)>,
    ) -> Result<Vec<f32>> {
        if self.weights_vmm.is_unmapped() {
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)?;
        }
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let d = self.hidden_size;
        let ed = self.enc_hidden_size;
        let td = self.text_in_dim;

        let s_text = s_txt.max(1);
        let (lyric_slice, s_lyr) = lyric_f32.unwrap_or((text_ctx_f32, s_text));
        let silence_ref: Vec<f32>;
        let (ref_slice, t_ref) = if let Some((ra, tr)) = refer_audio_b64t {
            (ra, tr.max(5))
        } else {
            let tr = 750usize; // ComfyUI default 30s silence reference `[1, 64, 750]` at 25 Hz
            silence_ref = vec![0.0f32; 64 * tr];
            (&silence_ref[..], tr)
        };
        let t_ref_pad = ((t_ref + 4) / 5) * 5;
        let n_5hz = t_ref_pad / 5;
        let padded_t = ((t_len + 1) / 2) * 2;
        let seq_dit = padded_t / 2;
        let s_enc_total = s_lyr + 1 + s_text;
        let max_seq = seq_dit
            .max(s_enc_total)
            .max(t_ref_pad)
            .max(n_5hz * 6)
            .max(16);
        let max_dim = d.max(ed);
        let max_inter = self.intermediate_size.max(ed * 3);

        let align = |n: usize| (n + 255) & !255;
        let buf_main = align(b.max(n_5hz) * max_seq.max(6) * max_dim * 2);
        let q_dim_max = self.num_heads.max(self.enc_num_heads) * self.head_dim;
        let q_bytes = align(b.max(n_5hz) * max_seq.max(6) * q_dim_max * 2);
        let ff_bytes = align(b.max(n_5hz) * max_seq.max(6) * 2 * max_inter * 2);
        let rope_bytes = align(max_seq * (self.head_dim / 2) * 4);
        let slide_bytes = align(if seq_dit > 128 || s_lyr > 128 || t_ref > 128 {
            max_seq * max_seq * 4
        } else {
            256
        });
        let mod_bytes = align(6 * max_dim * 2);
        let lin_sc_bytes = align(b.max(n_5hz) * max_seq.max(6) * 2 * max_inter * 2 + (16 << 20));
        let needed = 3 * buf_main
            + 5 * q_bytes
            + 2 * ff_bytes
            + 2 * rope_bytes
            + slide_bytes
            + mod_bytes
            + lin_sc_bytes;
        if self.scratch_cap < needed || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.scratch_cap = needed;
        }
        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
        let mut cur = s_base;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_x = take(buf_main);
        let d_norm = take(buf_main);
        let d_enc = take(buf_main);
        let d_q = take(q_bytes);
        let d_k = take(q_bytes);
        let d_v = take(q_bytes);
        let d_k_exp = take(q_bytes);
        let d_v_exp = take(q_bytes);
        let d_ff_gu = take(ff_bytes);
        let d_ff_mid = take(ff_bytes);
        let d_cos = take(rope_bytes);
        let d_sin = take(rope_bytes);
        let d_slide = take(slide_bytes);
        let d_mod = take(mod_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        let mut lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        let (cos_tab, sin_tab) = Self::build_rope_tables(max_seq, self.head_dim, 1_000_000.0);
        unsafe {
            self.backend
                .h2d_copy_sync((d_cos) as *mut c_void, bytemuck::cast_slice(&cos_tab))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_sin) as *mut c_void, bytemuck::cast_slice(&sin_tab))
        }?;

        // 1. Condition Encoder (`text_projector` + `lyric_encoder` + `timbre_encoder`):
        let b_in_txt = if s_txt > 0 && ctx_dim > 0 {
            (text_ctx_f32.len() / (s_txt * ctx_dim)).max(1)
        } else {
            1
        };
        let mut text_emb = vec![bf16::from_f32(0.0); b * s_text * ed];
        for bi in 0..b {
            let sb = bi.min(b_in_txt - 1);
            for si in 0..s_text {
                for o in 0..ed {
                    let mut acc = 0.0f32;
                    if s_txt > 0 && ctx_dim > 0 {
                        let row = &text_ctx_f32
                            [(sb * s_txt + si) * ctx_dim..(sb * s_txt + si + 1) * ctx_dim];
                        for i in 0..td.min(ctx_dim) {
                            acc += row[i] * self.text_proj_w[o * td + i];
                        }
                    }
                    text_emb[(bi * s_text + si) * ed + o] = bf16::from_f32(acc);
                }
            }
        }

        // Lyric encoder:
        let b_in_lyr = if s_lyr > 0 && ctx_dim > 0 {
            (lyric_slice.len() / (s_lyr * ctx_dim)).max(1)
        } else {
            1
        };
        let mut lyr_in = vec![bf16::from_f32(0.0); b * s_lyr * ed];
        for bi in 0..b {
            let sb = bi.min(b_in_lyr - 1);
            for si in 0..s_lyr {
                for o in 0..ed {
                    let mut acc = self.lyric_embed_b[o];
                    if s_lyr > 0 && ctx_dim > 0 && !lyric_slice.is_empty() {
                        let row = &lyric_slice
                            [(sb * s_lyr + si) * ctx_dim..(sb * s_lyr + si + 1) * ctx_dim];
                        for i in 0..td.min(ctx_dim) {
                            acc += row[i] * self.lyric_embed_w[o * td + i];
                        }
                    }
                    lyr_in[(bi * s_lyr + si) * ed + o] = bf16::from_f32(acc);
                }
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&lyr_in))
        }?;
        if s_lyr > 128 {
            let mut sbias = vec![0.0f32; s_lyr * s_lyr];
            for qi in 0..s_lyr {
                for ki in 0..s_lyr {
                    if qi.abs_diff(ki) > 128 {
                        sbias[qi * s_lyr + ki] = -1.0e9;
                    }
                }
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_slide) as *mut c_void, bytemuck::cast_slice(&sbias))
            }?;
        }
        Self::run_unmodulated_gqa_stack(
            &self.backend,
            &self.lyric_layers,
            self.lyric_norm_w,
            w_base,
            d_x,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_k_exp,
            d_v_exp,
            d_ff_gu,
            d_ff_mid,
            d_cos,
            d_sin,
            Some(d_slide),
            b,
            s_lyr,
            ed,
            self.enc_num_heads,
            self.enc_num_kv_heads,
            self.head_dim,
            &mut lscratch,
        )?;
        let mut lyr_out = vec![bf16::from_f32(0.0); b * s_lyr * ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut lyr_out),
                (d_x) as *const c_void,
            )
        }?;

        // Timbre encoder (runs on `[1, t_ref, 64]` reference audio, takes `hidden[:, 0, :]` unpacked per batch item):
        let mut tim_in = vec![bf16::from_f32(0.0); t_ref * ed];
        for ti in 0..t_ref {
            for o in 0..ed {
                let mut acc = self.timbre_embed_b[o];
                for c in 0..64 {
                    let v = if c * t_ref + ti < ref_slice.len() {
                        ref_slice[c * t_ref + ti]
                    } else {
                        0.0
                    };
                    acc += v * self.timbre_embed_w[o * 64 + c];
                }
                tim_in[ti * ed + o] = bf16::from_f32(acc);
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&tim_in))
        }?;
        if t_ref > 128 {
            let mut sbias = vec![0.0f32; t_ref * t_ref];
            for qi in 0..t_ref {
                for ki in 0..t_ref {
                    if qi.abs_diff(ki) > 128 {
                        sbias[qi * t_ref + ki] = -1.0e9;
                    }
                }
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_slide) as *mut c_void, bytemuck::cast_slice(&sbias))
            }?;
        }
        Self::run_unmodulated_gqa_stack(
            &self.backend,
            &self.timbre_layers,
            self.timbre_norm_w,
            w_base,
            d_x,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_k_exp,
            d_v_exp,
            d_ff_gu,
            d_ff_mid,
            d_cos,
            d_sin,
            Some(d_slide),
            1,
            t_ref,
            ed,
            self.enc_num_heads,
            self.enc_num_kv_heads,
            self.head_dim,
            &mut lscratch,
        )?;
        let mut tim_tok0 = vec![bf16::from_f32(0.0); ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut tim_tok0),
                (d_x) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // Pack `[lyric_out (s_lyr), timbre (1), text_emb (s_text)]`:
        let mut enc_packed = vec![bf16::from_f32(0.0); b * s_enc_total * ed];
        for bi in 0..b {
            let dst = &mut enc_packed[bi * s_enc_total * ed..(bi + 1) * s_enc_total * ed];
            dst[..s_lyr * ed].copy_from_slice(&lyr_out[bi * s_lyr * ed..(bi + 1) * s_lyr * ed]);
            let tim_src: Vec<bf16> = if bi == 0 {
                tim_tok0.clone()
            } else {
                self.timbre_special_tok
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect()
            };
            dst[s_lyr * ed..(s_lyr + 1) * ed].copy_from_slice(&tim_src);
            dst[(s_lyr + 1) * ed..]
                .copy_from_slice(&text_emb[bi * s_text * ed..(bi + 1) * s_text * ed]);
        }

        // 2. Tokenizer + FSQ + Detokenizer for `src_latents` (`lm_hints`):
        // Project `ref_slice [64, t_ref]` -> `[n_5hz, 5, ed]` -> `embed_tokens` -> prepend `special_token` -> `[n_5hz, 6, ed]`:
        let mut pool_in = vec![bf16::from_f32(0.0); n_5hz * 5 * ed];
        for w5 in 0..n_5hz {
            for p in 0..5 {
                let ti = w5 * 5 + p;
                for o in 0..ed {
                    let mut acc = self.tok_acoustic_b[o];
                    if ti < t_ref {
                        for c in 0..64 {
                            let v = if c * t_ref + ti < ref_slice.len() {
                                ref_slice[c * t_ref + ti]
                            } else {
                                0.0
                            };
                            acc += v * self.tok_acoustic_w[o * 64 + c];
                        }
                    }
                    pool_in[(w5 * 5 + p) * ed + o] = bf16::from_f32(acc);
                }
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&pool_in))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.tok_pool_embed,
                w_base,
                d_norm as *const c_void,
                d_q as *mut c_void,
                n_5hz * 5,
                &lscratch,
            )
        }?;
        let mut pool_emb = vec![bf16::from_f32(0.0); n_5hz * 5 * ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut pool_emb),
                (d_q) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        let sp_bf16: Vec<bf16> = self
            .tok_pool_special
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect();
        let mut pool_6 = vec![bf16::from_f32(0.0); n_5hz * 6 * ed];
        for w5 in 0..n_5hz {
            pool_6[w5 * 6 * ed..(w5 * 6 + 1) * ed].copy_from_slice(&sp_bf16);
            pool_6[(w5 * 6 + 1) * ed..(w5 + 1) * 6 * ed]
                .copy_from_slice(&pool_emb[w5 * 5 * ed..(w5 + 1) * 5 * ed]);
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&pool_6))
        }?;
        // Note: AttentionPooler and Detokenizer use default `RotaryEmbedding(base=10000.0)`!
        let (cos_10k, sin_10k) = Self::build_rope_tables(16, self.head_dim, 10_000.0);
        unsafe {
            self.backend
                .h2d_copy_sync((d_cos) as *mut c_void, bytemuck::cast_slice(&cos_10k))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_sin) as *mut c_void, bytemuck::cast_slice(&sin_10k))
        }?;
        Self::run_unmodulated_gqa_stack(
            &self.backend,
            &self.tok_pool_layers,
            self.tok_pool_norm_w,
            w_base,
            d_x,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_k_exp,
            d_v_exp,
            d_ff_gu,
            d_ff_mid,
            d_cos,
            d_sin,
            None,
            n_5hz,
            6,
            ed,
            16,
            8,
            self.head_dim,
            &mut lscratch,
        )?;
        let mut pool_out = vec![bf16::from_f32(0.0); n_5hz * 6 * ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut pool_out),
                (d_x) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // FSQ (`levels = [8, 8, 8, 5, 5, 5]`):
        let fsq_levels = [8.0f32, 8.0, 8.0, 5.0, 5.0, 5.0];
        let mut fsq_5hz = vec![bf16::from_f32(0.0); n_5hz * ed];
        for w5 in 0..n_5hz {
            let tok0 = &pool_out[w5 * 6 * ed..w5 * 6 * ed + ed];
            let mut codes = [0.0f32; 6];
            for c_i in 0..6 {
                let mut s = self.fsq_in_b[c_i];
                for j in 0..ed {
                    s += tok0[j].to_f32() * self.fsq_in_w[c_i * ed + j];
                }
                let l = fsq_levels[c_i];
                let half_l = (l - 1.0) * (1.0 - 1e-3) * 0.5;
                let offset = if (l as i32) % 2 == 0 { 0.5 } else { 0.0 };
                let shift = (offset / half_l).atanh();
                let z = (s + shift).tanh() * half_l - offset;
                let q = z.round();
                codes[c_i] = q / (l.floor() * 0.5).max(1.0); // `(l // 2)`: 4 for 8, 2 for 5!
                let half_width = ((l as i32) / 2) as f32;
                codes[c_i] = q / half_width;
            }
            for o in 0..ed {
                let mut s = self.fsq_out_b[o];
                for c_i in 0..6 {
                    s += codes[c_i] * self.fsq_out_w[o * 6 + c_i];
                }
                fsq_5hz[w5 * ed + o] = bf16::from_f32(s);
            }
        }

        // Detokenizer: `embed_tokens [n_5hz, ed]` -> repeat 5 + `special_tokens [5, ed]` -> 2 layers -> `proj_out -> [n_5hz * 5, 64]`:
        unsafe {
            self.backend
                .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&fsq_5hz))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.detok_embed,
                w_base,
                d_norm as *const c_void,
                d_q as *mut c_void,
                n_5hz,
                &lscratch,
            )
        }?;
        let mut detok_e = vec![bf16::from_f32(0.0); n_5hz * ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut detok_e),
                (d_q) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        let mut detok_in = vec![bf16::from_f32(0.0); n_5hz * 5 * ed];
        for w5 in 0..n_5hz {
            for p in 0..5 {
                for o in 0..ed {
                    let v = detok_e[w5 * ed + o].to_f32() + self.detok_special[p * ed + o];
                    detok_in[(w5 * 5 + p) * ed + o] = bf16::from_f32(v);
                }
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&detok_in))
        }?;
        Self::run_unmodulated_gqa_stack(
            &self.backend,
            &self.detok_layers,
            self.detok_norm_w,
            w_base,
            d_x,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_k_exp,
            d_v_exp,
            d_ff_gu,
            d_ff_mid,
            d_cos,
            d_sin,
            None,
            n_5hz,
            5,
            ed,
            16,
            8,
            self.head_dim,
            &mut lscratch,
        )?;
        let mut detok_h = vec![bf16::from_f32(0.0); n_5hz * 5 * ed];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut detok_h),
                (d_x) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;
        let lm_len = n_5hz * 5;
        let mut lm_hints = vec![0.0f32; lm_len * 64];
        for ti in 0..lm_len {
            for c in 0..64 {
                let mut s = self.detok_out_b[c];
                for o in 0..ed {
                    s += detok_h[ti * ed + o].to_f32() * self.detok_out_w[c * ed + o];
                }
                lm_hints[ti * 64 + c] = s;
            }
        }

        // Restore 1e6 RoPE tables for main DiT:
        unsafe {
            self.backend
                .h2d_copy_sync((d_cos) as *mut c_void, bytemuck::cast_slice(&cos_tab))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_sin) as *mut c_void, bytemuck::cast_slice(&sin_tab))
        }?;
        if seq_dit > 128 {
            let mut sbias = vec![0.0f32; seq_dit * seq_dit];
            for qi in 0..seq_dit {
                for ki in 0..seq_dit {
                    if qi.abs_diff(ki) > 128 {
                        sbias[qi * seq_dit + ki] = -1.0e9;
                    }
                }
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_slide) as *mut c_void, bytemuck::cast_slice(&sbias))
            }?;
        }

        // 3. `proj_in.1` `Conv1d(192 -> D, k=2, s=2)` on `cat([src_latents(64), chunk_masks=1.0(64), noisy_x(64)])`:
        let mut dit_in = vec![bf16::from_f32(0.0); b * seq_dit * d];
        for bi in 0..b {
            for p in 0..seq_dit {
                for o in 0..d {
                    let mut s = self.proj_in_b[o];
                    for k in 0..2 {
                        let ti = p * 2 + k;
                        if ti < t_len {
                            for c in 0..64 {
                                let src_v = if ti < lm_len {
                                    lm_hints[ti * 64 + c]
                                } else {
                                    0.0
                                };
                                let mask_v = 1.0f32;
                                let x_v = x_b64t[(bi * 64 + c) * t_len + ti];
                                s += src_v * self.proj_in_w[(o * 192 + c) * 2 + k];
                                s += mask_v * self.proj_in_w[(o * 192 + 64 + c) * 2 + k];
                                s += x_v * self.proj_in_w[(o * 192 + 128 + c) * 2 + k];
                            }
                        }
                    }
                    dit_in[(bi * seq_dit + p) * d + o] = bf16::from_f32(s);
                }
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_x) as *mut c_void, bytemuck::cast_slice(&dit_in))
        }?;

        // Project `enc_packed [B*s_enc_total, ed]` -> `d_enc [B*s_enc_total, d]` via `condition_embedder`:
        unsafe {
            self.backend
                .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&enc_packed))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.cond_embedder,
                w_base,
                d_norm as *const c_void,
                d_enc as *mut c_void,
                b * s_enc_total,
                &lscratch,
            )
        }?;

        // Dual timestep embed (`timestep = sigma`, `timestep - timestep_r = 0.0`):
        let (temb_t, proj_t) = Self::eval_ace15_timestep(
            sigma,
            &self.time_l1_w,
            &self.time_l1_b,
            &self.time_l2_w,
            &self.time_l2_b,
            &self.time_proj_w,
            &self.time_proj_b,
            d,
        );
        let (temb_r, proj_r) = Self::eval_ace15_timestep(
            0.0,
            &self.time_r_l1_w,
            &self.time_r_l1_b,
            &self.time_r_l2_w,
            &self.time_r_l2_b,
            &self.time_r_proj_w,
            &self.time_r_proj_b,
            d,
        );
        let temb: Vec<f32> = (0..d).map(|i| temb_t[i] + temb_r[i]).collect();
        let tproj: Vec<f32> = (0..6 * d).map(|i| proj_t[i] + proj_r[i]).collect();

        // 4. 24/32 `AceStepDiTLayer` blocks:
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let gqa_rep = self.num_heads / self.num_kv_heads;
        for (li, lyr) in self.dit_layers.iter().enumerate() {
            let mod_bf16: Vec<bf16> = (0..6 * d)
                .map(|i| bf16::from_f32(lyr.scale_shift_table[i] + tproj[i]))
                .collect();
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&mod_bf16))
            }?;
            let shift_msa = d_mod as *const c_void;
            let scale_msa = (d_mod + d * 2) as *const c_void;
            let gate_msa = (d_mod + 2 * d * 2) as *const c_void;
            let c_shift_mlp = (d_mod + 3 * d * 2) as *const c_void;
            let c_scale_mlp = (d_mod + 4 * d * 2) as *const c_void;
            let gate_mlp = (d_mod + 5 * d * 2) as *const c_void;

            // Self-attention:
            unsafe {
                dk_rms_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(lyr.self_attn.in_norm_w) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_dit) as i64,
                    d as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
            for bi in 0..b {
                unsafe {
                    exec_scale_shift_inplace_bf16(
                        (d_norm + bi * seq_dit * d * 2) as *mut c_void,
                        scale_msa,
                        shift_msa,
                        d_ff_mid as *mut c_void,
                        seq_dit,
                        d,
                        stream,
                    );
                }
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.q_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.k_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_k as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.v_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_v as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dk_qk_rms_rope_split_half_bf16(
                        (d_q + bi * seq_dit * q_dim * 2) as *mut c_void,
                        q_dim as i64,
                        (d_k + bi * seq_dit * kv_dim * 2) as *mut c_void,
                        kv_dim as i64,
                        w_base.add(lyr.self_attn.q_norm_w) as *const c_void,
                        w_base.add(lyr.self_attn.k_norm_w) as *const c_void,
                        d_cos as *const f32,
                        d_sin as *const f32,
                        seq_dit as i64,
                        self.num_heads as i32,
                        self.num_kv_heads as i32,
                        self.head_dim as i32,
                        self.head_dim as i32,
                        1e-6,
                        0,
                        stream,
                    );
                }
            }
            if lyr.self_attn.sliding_window.is_some() && seq_dit > 128 {
                for kv_h in 0..self.num_kv_heads {
                    for r in 0..gqa_rep {
                        let q_h = kv_h * gqa_rep + r;
                        unsafe {
                            dinkster_kernels::dk_copy_2d_strided_bf16(
                                (d_k + kv_h * self.head_dim * 2) as *const c_void,
                                0,
                                kv_dim as i64,
                                (d_k_exp + q_h * self.head_dim * 2) as *mut c_void,
                                0,
                                q_dim as i64,
                                1,
                                (b * seq_dit) as i32,
                                (self.head_dim) as i32,
                                stream,
                            );
                            dinkster_kernels::dk_copy_2d_strided_bf16(
                                (d_v + kv_h * self.head_dim * 2) as *const c_void,
                                0,
                                kv_dim as i64,
                                (d_v_exp + q_h * self.head_dim * 2) as *mut c_void,
                                0,
                                q_dim as i64,
                                1,
                                (b * seq_dit) as i32,
                                (self.head_dim) as i32,
                                stream,
                            );
                        }
                    }
                }
                unsafe {
                    dk_masked_biased_sdpa_bf16(
                        d_q as *const c_void,
                        q_dim as i64,
                        d_k_exp as *const c_void,
                        q_dim as i64,
                        d_v_exp as *const c_void,
                        q_dim as i64,
                        d_slide as *const f32,
                        1,
                        std::ptr::null(),
                        d_norm as *mut c_void,
                        b as i32,
                        seq_dit as i32,
                        self.num_heads as i32,
                        self.head_dim as i32,
                        1.0 / (self.head_dim as f32).sqrt(),
                        0,
                        stream,
                    );
                }
            } else {
                unsafe {
                    {
                        let _abg = dinkster_nn::AttentionBlockGuard::new(li);
                        flash_attn_bf16_pag_aware(
                            d_q as *const c_void,
                            (seq_dit) * (q_dim),
                            q_dim,
                            d_k as *const c_void,
                            (seq_dit) * (kv_dim),
                            kv_dim,
                            d_v as *const c_void,
                            (seq_dit) * (kv_dim),
                            kv_dim,
                            d_norm as *mut c_void,
                            b,
                            seq_dit,
                            seq_dit,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            false,
                            stream,
                        )
                    }?;
                }
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.o_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        (d_x + bi * seq_dit * d * 2) as *mut c_void,
                        (d_q + bi * seq_dit * d * 2) as *const c_void,
                        ((seq_dit) * (d)) as i64,
                        (d) as i64,
                        gate_msa,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (seq_dit) as i32,
                        (d) as i32,
                        stream,
                    );
                }
            }

            // Cross-attention (`cross_attn_norm` -> Q/K per-head RMSNorm -> GQA SDPA -> residual):
            unsafe {
                dk_rms_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(lyr.cross_norm_w) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_dit) as i64,
                    d as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.cross_q,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.cross_k,
                    w_base,
                    d_enc as *const c_void,
                    d_k as *mut c_void,
                    b * s_enc_total,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.cross_v,
                    w_base,
                    d_enc as *const c_void,
                    d_v as *mut c_void,
                    b * s_enc_total,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_rms_norm_bf16(
                    d_q as *const c_void,
                    w_base.add(lyr.cross_q_norm_w) as *const c_void,
                    d_q as *mut c_void,
                    (b * seq_dit * self.num_heads) as i64,
                    self.head_dim as i64,
                    1e-6,
                    0,
                    stream,
                );
                dk_rms_norm_bf16(
                    d_k as *const c_void,
                    w_base.add(lyr.cross_k_norm_w) as *const c_void,
                    d_k as *mut c_void,
                    (b * s_enc_total * self.num_kv_heads) as i64,
                    self.head_dim as i64,
                    1e-6,
                    0,
                    stream,
                );
                dinkster_kernels::flash_attn_bf16_checked(
                    d_q as *const c_void,
                    (seq_dit) * (q_dim),
                    q_dim,
                    d_k as *const c_void,
                    (s_enc_total) * (kv_dim),
                    kv_dim,
                    d_v as *const c_void,
                    (s_enc_total) * (kv_dim),
                    kv_dim,
                    d_norm as *mut c_void,
                    b,
                    seq_dit,
                    s_enc_total,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.cross_o,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq_dit * d) as i64,
                    stream,
                );
            }

            // Modulated SwiGLU MLP:
            unsafe {
                dk_rms_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(lyr.self_attn.post_norm_w) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_dit) as i64,
                    d as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
            for bi in 0..b {
                unsafe {
                    exec_scale_shift_inplace_bf16(
                        (d_norm + bi * seq_dit * d * 2) as *mut c_void,
                        c_scale_mlp,
                        c_shift_mlp,
                        d_ff_mid as *mut c_void,
                        seq_dit,
                        d,
                        stream,
                    );
                }
            }
            let inter = self.intermediate_size;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.gate_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_ff_mid as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.up_proj,
                    w_base,
                    d_norm as *const c_void,
                    (d_ff_mid + b * seq_dit * inter * 2) as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            unsafe {
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    d_ff_mid as *const c_void,
                    0,
                    inter as i64,
                    d_ff_gu as *mut c_void,
                    0,
                    (2 * inter) as i64,
                    1,
                    (b * seq_dit) as i32,
                    (inter) as i32,
                    stream,
                );
                dinkster_kernels::dk_copy_2d_strided_bf16(
                    (d_ff_mid + b * seq_dit * inter * 2) as *const c_void,
                    0,
                    inter as i64,
                    (d_ff_gu + inter * 2) as *mut c_void,
                    0,
                    (2 * inter) as i64,
                    1,
                    (b * seq_dit) as i32,
                    (inter) as i32,
                    stream,
                );
                dk_swiglu_bf16(
                    d_ff_gu as *const c_void,
                    d_ff_mid as *mut c_void,
                    (b * seq_dit) as i64,
                    inter as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &lyr.self_attn.down_proj,
                    w_base,
                    d_ff_mid as *const c_void,
                    d_q as *mut c_void,
                    b * seq_dit,
                    &lscratch,
                )
            }?;
            for bi in 0..b {
                unsafe {
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        (d_x + bi * seq_dit * d * 2) as *mut c_void,
                        (d_q + bi * seq_dit * d * 2) as *const c_void,
                        ((seq_dit) * (d)) as i64,
                        (d) as i64,
                        gate_mlp,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (seq_dit) as i32,
                        (d) as i32,
                        stream,
                    );
                }
            }
        }

        // 5. `norm_out` + `scale_shift_table [1, 2, D]` + `proj_out.1` `ConvTranspose1d(D -> 64, k=2, s=2)`:
        let out_mod: Vec<bf16> = (0..2 * d)
            .map(|i| bf16::from_f32(self.out_scale_shift[i] + temb[i % d]))
            .collect();
        unsafe {
            self.backend
                .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&out_mod))
        }?;
        unsafe {
            dk_rms_norm_bf16(
                d_x as *const c_void,
                w_base.add(self.norm_out_w) as *const c_void,
                d_norm as *mut c_void,
                (b * seq_dit) as i64,
                d as i64,
                1e-6,
                0,
                stream,
            );
        }
        for bi in 0..b {
            unsafe {
                exec_scale_shift_inplace_bf16(
                    (d_norm + bi * seq_dit * d * 2) as *mut c_void,
                    (d_mod + d * 2) as *const c_void,
                    d_mod as *const c_void,
                    d_ff_mid as *mut c_void,
                    seq_dit,
                    d,
                    stream,
                );
            }
        }
        let mut final_h = vec![bf16::from_f32(0.0); b * seq_dit * d];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut final_h),
                (d_norm) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        let _ = (
            &self.null_cond_emb,
            self.ones_head_w,
            dk_cast_bf16_to_f32,
            dk_cast_f32_to_bf16,
            DType::BF16,
        );

        // `ConvTranspose1d` weight layout is `[D, 64, 2]`: each input step `p` writes to output steps `2*p` (`k=0`) and `2*p + 1` (`k=1`):
        let mut out_b64t = vec![0.0f32; b * 64 * t_len];
        for bi in 0..b {
            for p in 0..seq_dit {
                let row = &final_h[(bi * seq_dit + p) * d..(bi * seq_dit + p + 1) * d];
                for k in 0..2 {
                    let ti = p * 2 + k;
                    if ti >= t_len {
                        continue;
                    }
                    for oc in 0..64 {
                        let mut s = self.proj_out_b[oc];
                        for ic in 0..d {
                            s += row[ic].to_f32() * self.proj_out_w[(ic * 64 + oc) * 2 + k];
                        }
                        out_b64t[(bi * 64 + oc) * t_len + ti] = s;
                    }
                }
            }
        }
        Ok(out_b64t)
    }
}

impl ParkableStage for AceStepV15Engine {
    fn stage_name(&self) -> &str {
        "ace_step_v1_5"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.weights_vmm, &mut self.host_mirror)?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.host_mirror)
    }
}
