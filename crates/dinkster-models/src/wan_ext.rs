//! Wan 2.1 / 2.2 Extended Variants (`WanCamera`, `Wan2.2-S2V` / `WanSound` + `FramePackMotioner`,
//! `WanAnimate`, and `WanMove` latent trajectory warping).

use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, DType};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_copy_2d_strided_bf16, dk_im2col_2d_nhwc_bf16, dk_layernorm_adaln_bf16,
    dk_patchify_3d_to_bf16, dk_qk_rms_rope_split_half_bf16, dk_relu_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_silu_bf16, flash_attn_bf16_strided_out_checked, EpilogueMode,
    InputAct,
};
use dinkster_nn::{exec_linear, pack_linear, BlobSink, LinearEncoding, LinearScratch, LinearSpec};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;

const WAN_EXT_EPS: f32 = 1e-6;

fn pack_bf16_slice(st: &SafetensorsFile, key: &str, builder: &mut impl BlobSink) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

/// Packs a 2D `Conv2d` `[C_out, C_in, kH, kW]` in `NHWC` `dk_im2col_2d_nhwc_bf16` column order `(kh, kw, cin)`!
fn pack_conv2d_nhwc_im2col(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let wk = format!("{prefix}.weight");
    let meta = st.meta(&wk)?;
    if meta.shape.len() != 4 {
        bail!("Expected 4D Conv2d weight at {wk}, got {:?}", meta.shape);
    }
    let (cout, cin, kh, kw) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
    let w_f32 = st.read_f32_vec(&wk)?;
    let in_feat = kh * kw * cin;
    let mut nhwc_bf16 = vec![bf16::from_f32(0.0); cout * in_feat];
    for co in 0..cout {
        for yh in 0..kh {
            for xw in 0..kw {
                for ci in 0..cin {
                    let src = (((co * cin) + ci) * kh + yh) * kw + xw;
                    let dst = co * in_feat + ((yh * kw + xw) * cin + ci);
                    nhwc_bf16[dst] = bf16::from_f32(w_f32[src]);
                }
            }
        }
    }
    let w_bytes: &[u8] = bytemuck::cast_slice(&nhwc_bf16);
    let (w_off, dst_w) = builder.alloc_aligned_slice(w_bytes.len());
    dst_w.copy_from_slice(w_bytes);

    let bk = format!("{prefix}.bias");
    let bias_off = if st.contains(&bk) {
        Some(pack_bf16_slice(st, &bk, builder)?)
    } else {
        None
    };

    Ok(LinearSpec {
        out_features: cout,
        in_features: in_feat,
        encoding: LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        },
    })
}

fn pack_conv3d_patch(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<(LinearSpec, (usize, usize, usize))> {
    let wk = format!("{prefix}.weight");
    let meta = st.meta(&wk)?;
    if meta.shape.len() != 5 {
        bail!("Expected 5D Conv3d weight at {wk}, got {:?}", meta.shape);
    }
    let (cout, cin, pt, ph, pw) = (
        meta.shape[0],
        meta.shape[1],
        meta.shape[2],
        meta.shape[3],
        meta.shape[4],
    );
    let w_off = pack_bf16_slice(st, &wk, builder)?;
    let bk = format!("{prefix}.bias");
    let bias_off = if st.contains(&bk) {
        Some(pack_bf16_slice(st, &bk, builder)?)
    } else {
        None
    };
    Ok((
        LinearSpec {
            out_features: cout,
            in_features: cin * pt * ph * pw,
            encoding: LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off,
                bias_off,
            },
        },
        (pt, ph, pw),
    ))
}

// ============================================================================
// 1. WanCamera (`control_adapter` Plucker Ray PixelUnshuffle(8) + Conv2d + ResBlock)
// ============================================================================

#[derive(Debug, Clone)]
pub struct WanCameraAdapterSpec {
    pub conv: LinearSpec,      // Conv2d(1536, dim, k=2, s=2) in NHWC im2col order
    pub res_conv1: LinearSpec, // Conv2d(dim, dim, k=3, p=1)
    pub res_conv2: LinearSpec, // Conv2d(dim, dim, k=3, p=1)
}

pub fn pack_wan_camera_adapter(
    st: &SafetensorsFile,
    pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<Option<WanCameraAdapterSpec>> {
    if !st.contains(&format!("{pfx}control_adapter.conv.weight")) {
        return Ok(None);
    }
    let conv = pack_conv2d_nhwc_im2col(st, &format!("{pfx}control_adapter.conv"), builder)?;
    let res_conv1 = pack_conv2d_nhwc_im2col(
        st,
        &format!("{pfx}control_adapter.residual_blocks.0.conv1"),
        builder,
    )?;
    let res_conv2 = pack_conv2d_nhwc_im2col(
        st,
        &format!("{pfx}control_adapter.residual_blocks.0.conv2"),
        builder,
    )?;
    Ok(Some(WanCameraAdapterSpec {
        conv,
        res_conv1,
        res_conv2,
    }))
}

/// Converts 6-channel `[B, 6, F_px, H_px, W_px]` Plucker rays (or 24-channel `[B, 24, F_lat, H_px, W_px]`)
/// into `PixelUnshuffle(8)` `[B * F_lat, H_lat, W_lat, 1536]` NHWC BF16 ready for `WanCameraAdapterSpec`!
pub fn unshuffle_wan_camera_plucker_to_nhwc_bf16(
    rays_f32: &[f32],
    b: usize,
    c_in: usize,
    f_in: usize,
    h_px: usize,
    w_px: usize,
    f_lat: usize,
) -> Result<Vec<bf16>> {
    if h_px % 8 != 0 || w_px % 8 != 0 {
        bail!("WanCamera Plucker H_px={h_px}, W_px={w_px} must be divisible by 8");
    }
    let h_lat = h_px / 8;
    let w_lat = w_px / 8;
    let hw_px = h_px * w_px;

    // Step A: ensure `[B, 24, F_lat, H_px, W_px]`
    let packed_24: Vec<f32> = if c_in == 24 && f_in == f_lat {
        rays_f32.to_vec()
    } else if c_in == 6 {
        // Repeat frame 0 4x (`F_px + 3` -> `4 * F_lat`) and pack groups of 4 frames into 24 channels (`c * 4 + dt` or `dt * 6 + c` per `nodes_camera_trajectory.py`: `cat([first_frame_repeated_3, plucker], dim=2)` reshaped `(B, 6, F_lat, 4, H, W) -> permute(0, 1, 3, 2, 4, 5) -> (B, 24, F_lat, H, W)`)
        let mut out = vec![0.0f32; b * 24 * f_lat * hw_px];
        for bi in 0..b {
            for ci in 0..6 {
                for fl in 0..f_lat {
                    for dt in 0..4 {
                        let ext_t = fl * 4 + dt;
                        let src_t = ext_t.saturating_sub(3).min(f_in.saturating_sub(1));
                        let c24 = ci * 4 + dt;
                        let src_off = ((bi * 6 + ci) * f_in + src_t) * hw_px;
                        let dst_off = ((bi * 24 + c24) * f_lat + fl) * hw_px;
                        out[dst_off..dst_off + hw_px]
                            .copy_from_slice(&rays_f32[src_off..src_off + hw_px]);
                    }
                }
            }
        }
        out
    } else if c_in == 1536 && f_in == f_lat {
        // Already `[B, 1536, F_lat, H_lat, W_lat]`! Transpose to `[B * F_lat, H_lat, W_lat, 1536]` NHWC BF16
        let hw_lat = h_lat * w_lat;
        let mut nhwc = vec![bf16::from_f32(0.0); b * f_lat * hw_lat * 1536];
        for bi in 0..b {
            for fl in 0..f_lat {
                for y in 0..h_lat {
                    for x in 0..w_lat {
                        let dst_base = (((bi * f_lat + fl) * h_lat + y) * w_lat + x) * 1536;
                        let sp_idx = y * w_lat + x;
                        for c in 0..1536 {
                            nhwc[dst_base + c] = bf16::from_f32(
                                rays_f32[((bi * 1536 + c) * f_lat + fl) * hw_lat + sp_idx],
                            );
                        }
                    }
                }
            }
        }
        return Ok(nhwc);
    } else {
        bail!("Unsupported WanCamera input channels c_in={c_in} (expected 6, 24, or 1536)");
    };

    // Step B: `nn.PixelUnshuffle(8)` on `[B, 24, F_lat, H_px, W_px]` -> `[B * F_lat, H_lat, W_lat, 1536]` NHWC BF16
    // PyTorch `PixelUnshuffle(r)`: `(C, H*r, W*r) -> (C, H, r, W, r) -> permute(0, 2, 4, 1, 3) -> (C * r * r, H, W)`
    let mut nhwc = vec![bf16::from_f32(0.0); b * f_lat * h_lat * w_lat * 1536];
    for bi in 0..b {
        for fl in 0..f_lat {
            for yl in 0..h_lat {
                for xl in 0..w_lat {
                    let dst_base = (((bi * f_lat + fl) * h_lat + yl) * w_lat + xl) * 1536;
                    for c24 in 0..24 {
                        let src_plane = ((bi * 24 + c24) * f_lat + fl) * hw_px;
                        for ry in 0..8 {
                            for rx in 0..8 {
                                let cout = (c24 * 8 + ry) * 8 + rx;
                                let v = packed_24[src_plane + (yl * 8 + ry) * w_px + (xl * 8 + rx)];
                                nhwc[dst_base + cout] = bf16::from_f32(v);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(nhwc)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_wan_camera_adapter_add_bf16(
    backend: &CudaBackend,
    cam: &WanCameraAdapterSpec,
    stem_base: *const c_void,
    unshuffled_nhwc_bf16_dev: *const c_void, // [B * F_lat, H_lat, W_lat, 1536]
    x_vid_bf16_dev: *mut c_void,             // [B, F_lat * H_p * W_p, dim]
    col_buf_dev: *mut c_void,                // >= B * F_lat * H_p * W_p * max(6144, 9*dim) * 2
    act1_buf_dev: *mut c_void,               // >= B * F_lat * H_p * W_p * dim * 2
    act2_buf_dev: *mut c_void,               // >= B * F_lat * H_p * W_p * dim * 2
    b: usize,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    let stream = backend.compute_stream();
    let bf = b * f_lat;
    let h_p = h_lat / 2;
    let w_p = w_lat / 2;
    let rows = bf * h_p * w_p;

    // 1. `x_conv = conv(x_unshuffled)` (`k=2, s=2, p=0`) -> `act1_buf_dev [bf, h_p, w_p, dim]`
    dk_im2col_2d_nhwc_bf16(
        unshuffled_nhwc_bf16_dev,
        col_buf_dev,
        bf as i32,
        h_lat as i32,
        w_lat as i32,
        1536,
        h_p as i32,
        w_p as i32,
        2,
        2,
        2,
        2,
        0,
        0,
        stream,
    );
    exec_linear(
        backend,
        &cam.conv,
        stem_base,
        col_buf_dev,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        act1_buf_dev,
        lscratch,
    )?;

    // 2. `out = ReLU(res_conv1(x_conv))` (`k=3, s=1, p=1`) -> `act2_buf_dev`
    dk_im2col_2d_nhwc_bf16(
        act1_buf_dev,
        col_buf_dev,
        bf as i32,
        h_p as i32,
        w_p as i32,
        dim as i32,
        h_p as i32,
        w_p as i32,
        3,
        3,
        1,
        1,
        1,
        1,
        stream,
    );
    exec_linear(
        backend,
        &cam.res_conv1,
        stem_base,
        col_buf_dev,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        act2_buf_dev,
        lscratch,
    )?;
    dk_relu_bf16(act2_buf_dev, act2_buf_dev, (rows * dim) as i64, stream);

    // 3. `cam_out = res_conv2(out) + x_conv` -> `act1_buf_dev` (which is already `[B, F_lat * H_p * W_p, dim]`!) -> add onto `x_vid_bf16_dev`!
    dk_im2col_2d_nhwc_bf16(
        act2_buf_dev,
        col_buf_dev,
        bf as i32,
        h_p as i32,
        w_p as i32,
        dim as i32,
        h_p as i32,
        w_p as i32,
        3,
        3,
        1,
        1,
        1,
        1,
        stream,
    );
    exec_linear(
        backend,
        &cam.res_conv2,
        stem_base,
        col_buf_dev,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::AddResidual,
        act1_buf_dev,
        std::ptr::null(),
        std::ptr::null(),
        act1_buf_dev,
        lscratch,
    )?;
    dk_add_inplace_bf16(x_vid_bf16_dev, act1_buf_dev, (rows * dim) as i64, stream);
    Ok(())
}

// ============================================================================
// 2. Wan2.2-S2V (`WanSound`: CausalAudioEncoder + FramePackMotioner + 12 AudioInjectors)
// ============================================================================

#[derive(Debug, Clone)]
pub struct CausalConv1dHostWeights {
    pub weight_f32: Vec<f32>, // [c_out, c_in, 3]
    pub bias_f32: Vec<f32>,   // [c_out]
    pub c_in: usize,
    pub c_out: usize,
    pub stride: usize,
}

impl CausalConv1dHostWeights {
    fn load(st: &SafetensorsFile, prefix: &str, stride: usize) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        let meta = st.meta(&wk)?;
        let (c_out, c_in) = (meta.shape[0], meta.shape[1]);
        let weight_f32 = st.read_f32_vec(&wk)?;
        let bk = format!("{prefix}.bias");
        let bias_f32 = if st.contains(&bk) {
            st.read_f32_vec(&bk)?
        } else {
            vec![0.0f32; c_out]
        };
        Ok(Self {
            weight_f32,
            bias_f32,
            c_in,
            c_out,
            stride,
        })
    }

    /// Replicate left-pad `(k - 1, 0) = (2, 0)` 1D causal convolution on `[batch, c_in, t_in]` -> `[batch, t_out, c_out]`.
    fn forward_to_btc(&self, x_bct: &[f32], batch: usize, t_in: usize) -> (Vec<f32>, usize) {
        let t_out = (t_in + 2 - 3) / self.stride + 1;
        let mut out_btc = vec![0.0f32; batch * t_out * self.c_out];
        for bi in 0..batch {
            for ti in 0..t_out {
                let p0 = ti * self.stride;
                let idx_k = [
                    p0.saturating_sub(2),
                    p0.saturating_sub(1),
                    (p0).min(t_in.saturating_sub(1)),
                ];
                let dst_row = &mut out_btc[(bi * t_out + ti) * self.c_out..][..self.c_out];
                for co in 0..self.c_out {
                    let mut acc = self.bias_f32[co];
                    let w_co = &self.weight_f32[co * self.c_in * 3..][..self.c_in * 3];
                    for ci in 0..self.c_in {
                        let x_ci = &x_bct[(bi * self.c_in + ci) * t_in..][..t_in];
                        let w_ci = &w_co[ci * 3..][..3];
                        acc += x_ci[idx_k[0]] * w_ci[0]
                            + x_ci[idx_k[1]] * w_ci[1]
                            + x_ci[idx_k[2]] * w_ci[2];
                    }
                    dst_row[co] = acc;
                }
            }
        }
        (out_btc, t_out)
    }
}

fn layernorm_silu_btc_to_bct(x_btc: &[f32], batch: usize, t_len: usize, c_dim: usize) -> Vec<f32> {
    let mut out_bct = vec![0.0f32; batch * c_dim * t_len];
    for bi in 0..batch {
        for ti in 0..t_len {
            let row = &x_btc[(bi * t_len + ti) * c_dim..][..c_dim];
            let mean = row.iter().sum::<f32>() / (c_dim as f32);
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (c_dim as f32);
            let inv = 1.0f32 / (var + 1e-6).sqrt();
            for ci in 0..c_dim {
                let n = (row[ci] - mean) * inv;
                let silu = n / (1.0f32 + (-n).exp());
                out_bct[(bi * c_dim + ci) * t_len + ti] = silu;
            }
        }
    }
    out_bct
}

#[derive(Debug, Clone)]
pub struct WanS2vInjectorLayerSpec {
    pub block_id: usize,
    pub adain_linear: LinearSpec, // [2 * dim, dim]
    pub q: LinearSpec,
    pub norm_q_off: usize,
    pub k: LinearSpec,
    pub norm_k_off: usize,
    pub v: LinearSpec,
    pub o: LinearSpec,
}

#[derive(Debug, Clone)]
pub struct WanS2vSpec {
    pub trainable_cond_mask_off: usize, // [3, dim] BF16
    pub cond_encoder: Option<LinearSpec>,
    pub frame_packer_1x: LinearSpec,
    pub frame_packer_2x: LinearSpec,
    pub frame_packer_4x: LinearSpec,
    pub audio_layer_weights_f32: Vec<f32>, // [25]
    pub conv1_local: CausalConv1dHostWeights,
    pub conv1_global: CausalConv1dHostWeights,
    pub conv2: CausalConv1dHostWeights,
    pub conv3: CausalConv1dHostWeights,
    pub final_linear: LinearSpec,
    pub padding_token_bf16: Vec<bf16>, // [dim]
    pub injectors: Vec<WanS2vInjectorLayerSpec>,
}

/// Default `Wan2.2-S2V` 12 injected block indices (`comfy/ldm/wan/model.py:1242`).
pub const WAN_S2V_INJECT_BLOCKS: [usize; 12] = [0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39];

pub fn pack_wan_s2v(
    st: &SafetensorsFile,
    pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<Option<WanS2vSpec>> {
    if !st.contains(&format!("{pfx}trainable_cond_mask.weight"))
        || (!st.contains(&format!("{pfx}audio_injector.injector.0.q.weight"))
            && !st.contains(&format!("{pfx}audio_injector.injector.0.q.qweight")))
    {
        return Ok(None);
    }
    let trainable_cond_mask_off =
        pack_bf16_slice(st, &format!("{pfx}trainable_cond_mask.weight"), builder)?;
    let cond_encoder = if st.contains(&format!("{pfx}cond_encoder.weight")) {
        Some(pack_conv3d_patch(st, &format!("{pfx}cond_encoder"), builder)?.0)
    } else {
        None
    };
    let frame_packer_1x = pack_conv3d_patch(st, &format!("{pfx}frame_packer.proj"), builder)?.0;
    let frame_packer_2x = pack_conv3d_patch(st, &format!("{pfx}frame_packer.proj_2x"), builder)?.0;
    let frame_packer_4x = pack_conv3d_patch(st, &format!("{pfx}frame_packer.proj_4x"), builder)?.0;

    let audio_layer_weights_f32 = st.read_f32_vec(&format!("{pfx}casual_audio_encoder.weights"))?;
    let conv1_local = CausalConv1dHostWeights::load(
        st,
        &format!("{pfx}casual_audio_encoder.encoder.conv1_local.conv"),
        1,
    )?;
    let conv1_global = CausalConv1dHostWeights::load(
        st,
        &format!("{pfx}casual_audio_encoder.encoder.conv1_global.conv"),
        1,
    )?;
    let conv2 = CausalConv1dHostWeights::load(
        st,
        &format!("{pfx}casual_audio_encoder.encoder.conv2.conv"),
        2,
    )?;
    let conv3 = CausalConv1dHostWeights::load(
        st,
        &format!("{pfx}casual_audio_encoder.encoder.conv3.conv"),
        2,
    )?;
    let final_linear = pack_linear(
        st,
        &format!("{pfx}casual_audio_encoder.encoder.final_linear"),
        DType::BF16,
        None,
        builder,
    )?;
    let pad_f32 = st.read_f32_vec(&format!("{pfx}casual_audio_encoder.encoder.padding_tokens"))?;
    let padding_token_bf16: Vec<bf16> = pad_f32.into_iter().map(bf16::from_f32).collect();

    let mut injectors = Vec::new();
    for (ii, &blk_id) in WAN_S2V_INJECT_BLOCKS.iter().enumerate() {
        let ip = format!("{pfx}audio_injector.injector.{ii}");
        if !st.contains(&format!("{ip}.q.weight")) && !st.contains(&format!("{ip}.q.qweight")) {
            break;
        }
        let adain_linear = pack_linear(
            st,
            &format!("{pfx}audio_injector.injector_adain_layers.{ii}.linear"),
            DType::BF16,
            None,
            builder,
        )?;
        let q = pack_linear(st, &format!("{ip}.q"), DType::BF16, None, builder)?;
        let norm_q_off = pack_bf16_slice(st, &format!("{ip}.norm_q.weight"), builder)?;
        let k = pack_linear(st, &format!("{ip}.k"), DType::BF16, None, builder)?;
        let norm_k_off = pack_bf16_slice(st, &format!("{ip}.norm_k.weight"), builder)?;
        let v = pack_linear(st, &format!("{ip}.v"), DType::BF16, None, builder)?;
        let o = pack_linear(st, &format!("{ip}.o"), DType::BF16, None, builder)?;
        injectors.push(WanS2vInjectorLayerSpec {
            block_id: blk_id,
            adain_linear,
            q,
            norm_q_off,
            k,
            norm_k_off,
            v,
            o,
        });
    }

    Ok(Some(WanS2vSpec {
        trainable_cond_mask_off,
        cond_encoder,
        frame_packer_1x,
        frame_packer_2x,
        frame_packer_4x,
        audio_layer_weights_f32,
        conv1_local,
        conv1_global,
        conv2,
        conv3,
        final_linear,
        padding_token_bf16,
        injectors,
    }))
}

/// Encodes Wav2Vec2 `[B, 25, 1024, T_aud]` (or already layer-mixed `[B, 1024, T_aud]`) through
/// `CausalAudioEncoder` (`conv1_local`/`conv1_global` -> `conv2` -> `conv3`), returning:
/// - `local_tokens_bf16`: `[B * F_lat, 5, dim]` (`4` local tokens + `1` learned padding token)
/// - `global_pre_linear_bf16`: `[B * F_lat, dim]` (to be passed through `s2v.final_linear` on GPU!)
pub fn encode_wan_s2v_audio_pre_final_bf16(
    s2v: &WanS2vSpec,
    audio_f32: &[f32],
    b: usize,
    f_lat: usize,
    dim: usize,
) -> Result<(Vec<bf16>, Vec<bf16>)> {
    let t_aud = f_lat * 4;
    let c_aud = s2v.conv1_local.c_in; // 1024
    let n_layers = s2v.audio_layer_weights_f32.len(); // 25

    // Mix 25 Wav2Vec2 layers via `SiLU(weights)` (or accept already-mixed `[B, 1024, T_aud]`)
    let mut mixed_bct = vec![0.0f32; b * c_aud * t_aud];
    if audio_f32.len() >= b * n_layers * c_aud * t_aud {
        let total_t = audio_f32.len() / (b * n_layers * c_aud);
        let silu_w: Vec<f32> = s2v
            .audio_layer_weights_f32
            .iter()
            .map(|&w| w / (1.0 + (-w).exp()))
            .collect();
        let w_sum: f32 = silu_w.iter().sum::<f32>().max(1e-8);
        for bi in 0..b {
            for li in 0..n_layers {
                let mw = silu_w[li] / w_sum;
                for ci in 0..c_aud {
                    let src = &audio_f32[((bi * n_layers + li) * c_aud + ci) * total_t..][..t_aud];
                    let dst = &mut mixed_bct[(bi * c_aud + ci) * t_aud..][..t_aud];
                    for ti in 0..t_aud {
                        dst[ti] += src[ti] * mw;
                    }
                }
            }
        }
    } else if audio_f32.len() >= b * c_aud * t_aud {
        let total_t = audio_f32.len() / (b * c_aud);
        for bi in 0..b {
            for ci in 0..c_aud {
                let src = &audio_f32[(bi * c_aud + ci) * total_t..][..t_aud];
                let dst = &mut mixed_bct[(bi * c_aud + ci) * t_aud..][..t_aud];
                dst.copy_from_slice(src);
            }
        }
    } else {
        bail!(
            "Wan2.2-S2V audio_embed too short ({}, expected >= {})",
            audio_f32.len(),
            b * c_aud * t_aud
        );
    }

    // Local branch (`num_token = 4`): `conv1_local` `[B, 4 * (dim/4), T_aud]` -> `(B*4, T_aud, dim/4)`
    let c1 = dim / 4;
    let (loc1_btc_raw, _) = s2v.conv1_local.forward_to_btc(&mixed_bct, b, t_aud);
    // Rearrange `b t (n c1)` -> `(b n) t c1`!
    let mut loc1_bn_tc = vec![0.0f32; (b * 4) * t_aud * c1];
    for bi in 0..b {
        for ti in 0..t_aud {
            for ni in 0..4 {
                let src = &loc1_btc_raw[(bi * t_aud + ti) * (4 * c1) + ni * c1..][..c1];
                let dst = &mut loc1_bn_tc[((bi * 4 + ni) * t_aud + ti) * c1..][..c1];
                dst.copy_from_slice(src);
            }
        }
    }
    let loc1_bct = layernorm_silu_btc_to_bct(&loc1_bn_tc, b * 4, t_aud, c1);
    let (loc2_btc, t2) = s2v.conv2.forward_to_btc(&loc1_bct, b * 4, t_aud);
    let loc2_bct = layernorm_silu_btc_to_bct(&loc2_btc, b * 4, t2, dim / 2);
    let (loc3_btc, t3) = s2v.conv3.forward_to_btc(&loc2_bct, b * 4, t2); // t3 == f_lat
    let loc3_bct = layernorm_silu_btc_to_bct(&loc3_btc, b * 4, t3, dim);

    // Pack `x_local`: `[(B * F_lat), 5, dim]` (`4` local tokens + `1` padding token)
    let mut local_bf16 = vec![bf16::from_f32(0.0); b * f_lat * 5 * dim];
    for bi in 0..b {
        for fl in 0..f_lat.min(t3) {
            for ni in 0..4 {
                let dst = &mut local_bf16[((bi * f_lat + fl) * 5 + ni) * dim..][..dim];
                for ci in 0..dim {
                    dst[ci] = bf16::from_f32(loc3_bct[((bi * 4 + ni) * dim + ci) * t3 + fl]);
                }
            }
            let pad_dst = &mut local_bf16[((bi * f_lat + fl) * 5 + 4) * dim..][..dim];
            pad_dst.copy_from_slice(&s2v.padding_token_bf16[..dim]);
        }
    }

    // Global branch (`1` token per frame): `conv1_global -> LN+SiLU -> conv2 -> LN+SiLU -> conv3 -> LN+SiLU`
    let (g1_btc, _) = s2v.conv1_global.forward_to_btc(&mixed_bct, b, t_aud);
    let g1_bct = layernorm_silu_btc_to_bct(&g1_btc, b, t_aud, c1);
    let (g2_btc, gt2) = s2v.conv2.forward_to_btc(&g1_bct, b, t_aud);
    let g2_bct = layernorm_silu_btc_to_bct(&g2_btc, b, gt2, dim / 2);
    let (g3_btc, gt3) = s2v.conv3.forward_to_btc(&g2_bct, b, gt2);
    let g3_bct = layernorm_silu_btc_to_bct(&g3_btc, b, gt3, dim);

    let mut global_pre_bf16 = vec![bf16::from_f32(0.0); b * f_lat * dim];
    for bi in 0..b {
        for fl in 0..f_lat.min(gt3) {
            let dst = &mut global_bf16_row(&mut global_pre_bf16, bi * f_lat + fl, dim);
            for ci in 0..dim {
                dst[ci] = bf16::from_f32(g3_bct[(bi * dim + ci) * gt3 + fl]);
            }
        }
    }
    Ok((local_bf16, global_pre_bf16))
}

#[inline]
fn global_bf16_row(buf: &mut [bf16], row: usize, dim: usize) -> &mut [bf16] {
    &mut buf[row * dim..(row + 1) * dim]
}

/// Projects `global_pre_bf16_dev` (`[B * F_lat, dim]`) through `s2v.final_linear` and applies `SiLU`
/// in-place (`AdaLayerNorm` expects `silu(temb)`!).
pub unsafe fn exec_wan_s2v_finalize_global_audio_bf16(
    be: &CudaBackend,
    s2v: &WanS2vSpec,
    stem_base: *const c_void,
    global_pre_bf16_dev: *const c_void,
    global_silu_out_dev: *mut c_void,
    bf_rows: usize,
    dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    exec_linear(
        be,
        &s2v.final_linear,
        stem_base,
        global_pre_bf16_dev,
        bf_rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        global_silu_out_dev,
        lscratch,
    )?;
    dk_silu_bf16(
        global_silu_out_dev,
        global_silu_out_dev,
        (bf_rows * dim) as i64,
        be.compute_stream(),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_wan_s2v_audio_injector_bf16(
    be: &CudaBackend,
    inj: &WanS2vInjectorLayerSpec,
    stem_base: *const c_void,
    x_vid_ptr: *mut c_void,              // [B, F_lat * H_p * W_p, dim]
    audio_local_bf16_dev: *const c_void, // [B * F_lat, 5, dim]
    audio_glob_silu_dev: *const c_void,  // [B * F_lat, dim] (already SiLU'd `audio_emb_global`)
    adain_mod_buf: *mut u8,              // [B * F_lat, 2 * dim]
    norm_buf_ptr: *mut c_void,           // [B * F_lat * H_p * W_p, dim]
    q_buf_ptr: *mut c_void,
    k_buf_ptr: *mut c_void,
    v_buf_ptr: *mut c_void,
    attn_out_ptr: *mut c_void,
    b: usize,
    f_p: usize,
    hw_p: usize,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    let stream = be.compute_stream();
    let stem_u8 = stem_base as *const u8;
    let bf = b * f_p;

    // 1. `AdaLayerNorm`: `(shift, scale) = adain_linear(silu(audio_emb_global))` (`norm_eps = 1e-5`)
    exec_linear(
        be,
        &inj.adain_linear,
        stem_base,
        audio_glob_silu_dev,
        bf,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        adain_mod_buf as *mut c_void,
        lscratch,
    )?;
    dk_layernorm_adaln_bf16(
        x_vid_ptr,
        std::ptr::null(),
        std::ptr::null(),
        adain_mod_buf as *const c_void,
        (2 * dim) as i64,
        0,
        adain_mod_buf.add(dim * 2) as *const c_void,
        (2 * dim) as i64,
        0,
        std::ptr::null(),
        std::ptr::null(),
        1,
        norm_buf_ptr,
        bf as i32,
        hw_p as i32,
        dim as i32,
        1e-5,
        stream,
    );

    // 2. `WanT2VCrossAttention` per-frame (`batch = B * F_lat, Sq = H_p * W_p, Skv = 5`)
    exec_linear(
        be,
        &inj.q,
        stem_base,
        norm_buf_ptr,
        bf * hw_p,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        attn_out_ptr,
        lscratch,
    )?;
    dk_rms_rope_2x2_strided_bf16(
        attn_out_ptr,
        (hw_p * dim) as i64,
        dim as i64,
        stem_u8.add(inj.norm_q_off) as *const c_void,
        std::ptr::null(),
        1,
        0,
        q_buf_ptr,
        (hw_p * dim) as i64,
        dim as i64,
        bf as i32,
        hw_p as i32,
        num_heads as i32,
        head_dim as i32,
        2,
        WAN_EXT_EPS,
        stream,
    );

    exec_linear(
        be,
        &inj.k,
        stem_base,
        audio_local_bf16_dev,
        bf * 5,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        attn_out_ptr,
        lscratch,
    )?;
    dk_rms_rope_2x2_strided_bf16(
        attn_out_ptr,
        (5 * dim) as i64,
        dim as i64,
        stem_u8.add(inj.norm_k_off) as *const c_void,
        std::ptr::null(),
        1,
        0,
        k_buf_ptr,
        (5 * dim) as i64,
        dim as i64,
        bf as i32,
        5,
        num_heads as i32,
        head_dim as i32,
        2,
        WAN_EXT_EPS,
        stream,
    );
    exec_linear(
        be,
        &inj.v,
        stem_base,
        audio_local_bf16_dev,
        bf * 5,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        v_buf_ptr,
        lscratch,
    )?;

    flash_attn_bf16_strided_out_checked(
        q_buf_ptr,
        hw_p * dim,
        dim,
        k_buf_ptr,
        5 * dim,
        dim,
        v_buf_ptr,
        5 * dim,
        dim,
        attn_out_ptr,
        hw_p * dim,
        dim,
        bf,
        hw_p,
        5,
        num_heads,
        num_heads,
        head_dim,
        false,
        stream,
    )?;

    exec_linear(
        be,
        &inj.o,
        stem_base,
        attn_out_ptr,
        bf * hw_p,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::AddResidual,
        x_vid_ptr,
        std::ptr::null(),
        std::ptr::null(),
        x_vid_ptr,
        lscratch,
    )
}

// ============================================================================
// 3. WanAnimate (`pose_patch_embedding` + `face_encoder` + 8 `face_adapter.fuser_blocks`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct WanAnimateFaceBlockSpec {
    pub linear1_q: LinearSpec,
    pub linear1_kv: LinearSpec, // [2 * dim, dim]
    pub q_norm_off: usize,      // [head_dim] BF16
    pub k_norm_off: usize,      // [head_dim] BF16
    pub linear2: LinearSpec,
}

#[derive(Debug, Clone)]
pub struct WanAnimateSpec {
    pub pose_patch_embedding: Option<LinearSpec>,
    pub face_conv1: CausalConv1dHostWeights, // [4096, 512, 3]
    pub face_conv2: CausalConv1dHostWeights, // [1024, 1024, 3]
    pub face_conv3: CausalConv1dHostWeights, // [1024, 1024, 3]
    pub face_out_proj: LinearSpec,           // [dim, 1024]
    pub face_padding_bf16: Vec<bf16>,        // [dim]
    pub direction_q_512x20: Vec<f32>,        // QR-orthogonalized [512, 20] motion basis
    pub fuser_blocks: Vec<WanAnimateFaceBlockSpec>,
}

fn qr_orthogonalize_512x20(w_512x20: &[f32]) -> Vec<f32> {
    let rows = 512usize;
    let cols = 20usize;
    let mut q = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            q[r * cols + c] = (w_512x20[r * cols + c] as f64) + if r == c { 1e-8 } else { 0.0 };
        }
    }
    for j in 0..cols {
        for i in 0..j {
            let mut dot = 0.0f64;
            for r in 0..rows {
                dot += q[r * cols + i] * q[r * cols + j];
            }
            for r in 0..rows {
                q[r * cols + j] -= dot * q[r * cols + i];
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            norm_sq += q[r * cols + j] * q[r * cols + j];
        }
        let inv = 1.0 / norm_sq.max(1e-24).sqrt();
        for r in 0..rows {
            q[r * cols + j] *= inv;
        }
    }
    q.into_iter().map(|v| v as f32).collect()
}

pub fn pack_wan_animate(
    st: &SafetensorsFile,
    pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<Option<WanAnimateSpec>> {
    if !st.contains(&format!(
        "{pfx}face_adapter.fuser_blocks.0.linear1_q.weight"
    )) && !st.contains(&format!(
        "{pfx}face_adapter.fuser_blocks.0.linear1_q.qweight"
    )) {
        return Ok(None);
    }
    let pose_patch_embedding = if st.contains(&format!("{pfx}pose_patch_embedding.weight")) {
        Some(pack_conv3d_patch(st, &format!("{pfx}pose_patch_embedding"), builder)?.0)
    } else {
        None
    };
    let face_conv1 =
        CausalConv1dHostWeights::load(st, &format!("{pfx}face_encoder.conv1_local.conv"), 1)?;
    let face_conv2 =
        CausalConv1dHostWeights::load(st, &format!("{pfx}face_encoder.conv2.conv"), 2)?;
    let face_conv3 =
        CausalConv1dHostWeights::load(st, &format!("{pfx}face_encoder.conv3.conv"), 2)?;
    let face_out_proj = pack_linear(
        st,
        &format!("{pfx}face_encoder.out_proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let pad_f32 = st.read_f32_vec(&format!("{pfx}face_encoder.padding_tokens"))?;
    let face_padding_bf16: Vec<bf16> = pad_f32.into_iter().map(bf16::from_f32).collect();

    let direction_q_512x20 = if st.contains(&format!("{pfx}motion_encoder.dec.direction.weight")) {
        let w = st.read_f32_vec(&format!("{pfx}motion_encoder.dec.direction.weight"))?;
        qr_orthogonalize_512x20(&w)
    } else {
        vec![0.0f32; 512 * 20]
    };

    let mut fuser_blocks = Vec::new();
    let mut fi = 0usize;
    loop {
        let fp = format!("{pfx}face_adapter.fuser_blocks.{fi}");
        if !st.contains(&format!("{fp}.linear1_q.weight"))
            && !st.contains(&format!("{fp}.linear1_q.qweight"))
        {
            break;
        }
        let linear1_q = pack_linear(st, &format!("{fp}.linear1_q"), DType::BF16, None, builder)?;
        let linear1_kv = pack_linear(st, &format!("{fp}.linear1_kv"), DType::BF16, None, builder)?;
        let q_norm_off = pack_bf16_slice(st, &format!("{fp}.q_norm.weight"), builder)?;
        let k_norm_off = pack_bf16_slice(st, &format!("{fp}.k_norm.weight"), builder)?;
        let linear2 = pack_linear(st, &format!("{fp}.linear2"), DType::BF16, None, builder)?;
        fuser_blocks.push(WanAnimateFaceBlockSpec {
            linear1_q,
            linear1_kv,
            q_norm_off,
            k_norm_off,
            linear2,
        });
        fi += 1;
    }

    Ok(Some(WanAnimateSpec {
        pose_patch_embedding,
        face_conv1,
        face_conv2,
        face_conv3,
        face_out_proj,
        face_padding_bf16,
        direction_q_512x20,
        fuser_blocks,
    }))
}

/// Runs `FaceEncoder` (`conv1_local -> conv2 -> conv3`, 4 heads) on `[B, T_px, 512]` (or projects
/// 20-dim motion coefficients `[B, T_px, 20]` via `direction_q_512x20`), returning `[B, T_lat_raw, 4, 1024]` BF16
/// ready for `face_out_proj` + zero-frame-0 padding into `[B * F_lat, 5, dim]`!
pub fn encode_wan_animate_face_pre_proj_bf16(
    anim: &WanAnimateSpec,
    face_input_f32: &[f32],
    b: usize,
    t_px: usize,
    in_feat_dim: usize,
) -> Result<(Vec<bf16>, usize)> {
    let mut motion_bct = vec![0.0f32; b * 512 * t_px];
    if in_feat_dim == 512 {
        for bi in 0..b {
            for ti in 0..t_px {
                for ci in 0..512 {
                    motion_bct[(bi * 512 + ci) * t_px + ti] =
                        face_input_f32[(bi * t_px + ti) * 512 + ci];
                }
            }
        }
    } else if in_feat_dim == 20 {
        for bi in 0..b {
            for ti in 0..t_px {
                let coeff = &face_input_f32[(bi * t_px + ti) * 20..][..20];
                for ci in 0..512 {
                    let q_row = &anim.direction_q_512x20[ci * 20..][..20];
                    let mut acc = 0.0f32;
                    for k in 0..20 {
                        acc += coeff[k] * q_row[k];
                    }
                    motion_bct[(bi * 512 + ci) * t_px + ti] = acc;
                }
            }
        }
    } else {
        // Raw RGB face crops `[B, 3, T_px, H_f, W_f]`: spatial average-pool into 20-dim motion basis
        let sp = face_input_f32.len() / (b * 3 * t_px).max(1);
        for bi in 0..b {
            for ti in 0..t_px {
                let mut coeff = [0.0f32; 20];
                for k in 0..20 {
                    let c_rgb = k % 3;
                    let plane = &face_input_f32[((bi * 3 + c_rgb) * t_px + ti) * sp..][..sp];
                    let stride = (sp / 20).max(1);
                    let start = (k * stride).min(sp.saturating_sub(1));
                    let end = ((k + 1) * stride).min(sp).max(start + 1);
                    coeff[k] =
                        plane[start..end].iter().sum::<f32>() / ((end - start).max(1) as f32);
                }
                for ci in 0..512 {
                    let q_row = &anim.direction_q_512x20[ci * 20..][..20];
                    let mut acc = 0.0f32;
                    for k in 0..20 {
                        acc += coeff[k] * q_row[k];
                    }
                    motion_bct[(bi * 512 + ci) * t_px + ti] = acc;
                }
            }
        }
    }

    let (c1_btc_raw, _) = anim.face_conv1.forward_to_btc(&motion_bct, b, t_px);
    let mut c1_bn_tc = vec![0.0f32; (b * 4) * t_px * 1024];
    for bi in 0..b {
        for ti in 0..t_px {
            for ni in 0..4 {
                let src = &c1_btc_raw[(bi * t_px + ti) * 4096 + ni * 1024..][..1024];
                let dst = &mut c1_bn_tc[((bi * 4 + ni) * t_px + ti) * 1024..][..1024];
                dst.copy_from_slice(src);
            }
        }
    }
    let c1_bct = layernorm_silu_btc_to_bct(&c1_bn_tc, b * 4, t_px, 1024);
    let (c2_btc, t2) = anim.face_conv2.forward_to_btc(&c1_bct, b * 4, t_px);
    let c2_bct = layernorm_silu_btc_to_bct(&c2_btc, b * 4, t2, 1024);
    let (c3_btc, t3) = anim.face_conv3.forward_to_btc(&c2_bct, b * 4, t2);
    let c3_bct = layernorm_silu_btc_to_bct(&c3_btc, b * 4, t3, 1024);

    // Return `[(B * t3 * 4), 1024]` BF16
    let mut out_bf16 = vec![bf16::from_f32(0.0); b * t3 * 4 * 1024];
    for bi in 0..b {
        for ti in 0..t3 {
            for ni in 0..4 {
                let dst = &mut out_bf16[((bi * t3 + ti) * 4 + ni) * 1024..][..1024];
                for ci in 0..1024 {
                    dst[ci] = bf16::from_f32(c3_bct[((bi * 4 + ni) * 1024 + ci) * t3 + ti]);
                }
            }
        }
    }
    Ok((out_bf16, t3))
}

/// Projects `pre_proj_bf16_dev` (`[B * t3 * 4, 1024]`) through `anim.face_out_proj` (`[dim, 1024]`),
/// appends `anim.face_padding_bf16` as the 5th token, and zero-pads frame 0 (`pad_face`) -> `[B * F_lat, 5, dim]` BF16!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_wan_animate_finalize_face_bf16(
    be: &CudaBackend,
    anim: &WanAnimateSpec,
    stem_base: *const c_void,
    pre_proj_bf16_dev: *const c_void,
    proj_tmp_dev: *mut c_void,       // [B * t3 * 4, dim]
    pad_tok_dev: *const c_void,      // [dim] BF16
    motion_vec_out_dev: *mut c_void, // [B * F_lat, 5, dim] (must be zero-initialized before call)
    b: usize,
    t3: usize,
    f_lat: usize,
    dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    if t3 == 0 || f_lat <= 1 {
        return Ok(());
    }
    let stream = be.compute_stream();
    exec_linear(
        be,
        &anim.face_out_proj,
        stem_base,
        pre_proj_bf16_dev,
        b * t3 * 4,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        proj_tmp_dev,
        lscratch,
    )?;
    let use_t = t3.min(f_lat - 1);
    for bi in 0..b {
        for ti in 0..use_t {
            // Frame `ti + 1` in `[B, F_lat, 5, dim]` (since frame 0 is `pad_face = zeros`!)
            let dst_f =
                (motion_vec_out_dev as *mut u8).add(((bi * f_lat + (ti + 1)) * 5) * dim * 2);
            let src_4 = (proj_tmp_dev as *const u8).add(((bi * t3 + ti) * 4) * dim * 2);
            dinkster_hal::d2d_copy_async(
                dst_f as *mut c_void,
                src_4 as *const c_void,
                4 * dim * 2,
                stream,
            )?;
            dinkster_hal::d2d_copy_async(
                dst_f.add(4 * dim * 2) as *mut c_void,
                pad_tok_dev,
                dim * 2,
                stream,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_wan_animate_pose_add_bf16(
    backend: &CudaBackend,
    pose_proj: &LinearSpec,
    stem_base: *const c_void,
    pose_latents_dev: *const c_void, // [B, 16, F_pose, H_lat, W_lat] F32
    f_pose: usize,
    x_vid_ptr: *mut c_void, // [B, F_lat * H_p * W_p, dim]
    patch_buf_ptr: *mut c_void,
    proj_buf_ptr: *mut c_void,
    b: usize,
    f_lat: usize,
    h_orig: usize,
    w_orig: usize,
    patch_size: (usize, usize, usize),
    dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    if f_lat <= 1 || f_pose == 0 {
        return Ok(());
    }
    let stream = backend.compute_stream();
    let (pt, ph, pw) = patch_size;
    let h_p = h_orig.div_ceil(ph);
    let w_p = w_orig.div_ceil(pw);
    let hw_p = h_p * w_p;
    let use_f = f_pose.min(f_lat - 1);

    dk_patchify_3d_to_bf16(
        pose_latents_dev,
        patch_buf_ptr,
        b as i32,
        16,
        f_pose as i32,
        h_orig as i32,
        w_orig as i32,
        pt as i32,
        ph as i32,
        pw as i32,
        0,
        stream,
    );
    exec_linear(
        backend,
        pose_proj,
        stem_base,
        patch_buf_ptr,
        b * f_pose * hw_p,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        proj_buf_ptr,
        lscratch,
    )?;
    // `x[:, :, 1 : use_f + 1] += pose_latents[:, :, :use_f]`
    for bi in 0..b {
        let dst = (x_vid_ptr as *mut u8).add((bi * f_lat + 1) * hw_p * dim * 2) as *mut c_void;
        let src = (proj_buf_ptr as *const u8).add(bi * f_pose * hw_p * dim * 2) as *const c_void;
        dk_add_inplace_bf16(dst, src, (use_f * hw_p * dim) as i64, stream);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_wan_animate_face_fuser_bf16(
    be: &CudaBackend,
    fb: &WanAnimateFaceBlockSpec,
    stem_base: *const c_void,
    x_vid_ptr: *mut c_void,             // [B * F_lat, H_p * W_p, dim]
    motion_vec_bf16_dev: *const c_void, // [B * F_lat, 5, dim]
    norm_feat_ptr: *mut c_void,
    norm_mot_ptr: *mut c_void,
    q_buf_ptr: *mut c_void,
    kv_buf_ptr: *mut u8, // [B * F_lat * 5, 2 * dim]
    attn_out_ptr: *mut c_void,
    b: usize,
    f_p: usize,
    hw_p: usize,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    let stream = be.compute_stream();
    let stem_u8 = stem_base as *const u8;
    let bf = b * f_p;

    // Non-affine `LayerNorm(dim, eps=1e-6)` on both `x` and `motion_vec`
    dk_layernorm_adaln_bf16(
        x_vid_ptr,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        std::ptr::null(),
        1,
        norm_feat_ptr,
        bf as i32,
        hw_p as i32,
        dim as i32,
        WAN_EXT_EPS,
        stream,
    );
    dk_layernorm_adaln_bf16(
        motion_vec_bf16_dev,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        std::ptr::null(),
        1,
        norm_mot_ptr,
        bf as i32,
        5,
        dim as i32,
        WAN_EXT_EPS,
        stream,
    );

    exec_linear(
        be,
        &fb.linear1_q,
        stem_base,
        norm_feat_ptr,
        bf * hw_p,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        q_buf_ptr,
        lscratch,
    )?;
    exec_linear(
        be,
        &fb.linear1_kv,
        stem_base,
        norm_mot_ptr,
        bf * 5,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        kv_buf_ptr as *mut c_void,
        lscratch,
    )?;

    // Per-head `RMSNorm(head_dim, eps=1e-6)` on `q` (`[bf * hw_p, dim]`) and `k` (`kv_buf_ptr[:, :dim]` with stride `2 * dim`)!
    dk_qk_rms_rope_split_half_bf16(
        q_buf_ptr,
        dim as i64,
        std::ptr::null_mut(),
        0,
        stem_u8.add(fb.q_norm_off) as *const c_void,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        (bf * hw_p) as i64,
        num_heads as i32,
        0,
        head_dim as i32,
        0,
        WAN_EXT_EPS,
        0,
        stream,
    );
    dk_qk_rms_rope_split_half_bf16(
        kv_buf_ptr as *mut c_void,
        (2 * dim) as i64,
        std::ptr::null_mut(),
        0,
        stem_u8.add(fb.k_norm_off) as *const c_void,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        (bf * 5) as i64,
        num_heads as i32,
        0,
        head_dim as i32,
        0,
        WAN_EXT_EPS,
        0,
        stream,
    );

    flash_attn_bf16_strided_out_checked(
        q_buf_ptr,
        hw_p * dim,
        dim,
        kv_buf_ptr as *const c_void,
        5 * 2 * dim,
        2 * dim,
        kv_buf_ptr.add(dim * 2) as *const c_void,
        5 * 2 * dim,
        2 * dim,
        attn_out_ptr,
        hw_p * dim,
        dim,
        bf,
        hw_p,
        5,
        num_heads,
        num_heads,
        head_dim,
        false,
        stream,
    )?;

    exec_linear(
        be,
        &fb.linear2,
        stem_base,
        attn_out_ptr,
        bf * hw_p,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::AddResidual,
        x_vid_ptr,
        std::ptr::null(),
        std::ptr::null(),
        x_vid_ptr,
        lscratch,
    )
}

/// Applies `trainable_cond_mask[row_idx]` (`[dim]` BF16) onto `[b, s_tokens, dim]` in-place.
pub unsafe fn exec_add_cond_mask_row_bf16(
    backend: &CudaBackend,
    stem_base: *const c_void,
    cond_mask_off: usize,
    row_idx: usize,
    x_ptr: *mut c_void,
    tmp_bcast_ptr: *mut c_void,
    b: usize,
    s_tokens: usize,
    dim: usize,
) {
    let stream = backend.compute_stream();
    let row_ptr = (stem_base as *const u8).add(cond_mask_off + row_idx * dim * 2) as *const c_void;
    dk_copy_2d_strided_bf16(
        row_ptr,
        0,
        0,
        tmp_bcast_ptr,
        (s_tokens * dim) as i64,
        dim as i64,
        b as i32,
        s_tokens as i32,
        dim as i32,
        stream,
    );
    dk_add_inplace_bf16(x_ptr, tmp_bcast_ptr, (b * s_tokens * dim) as i64, stream);
}

// ============================================================================
// 4. WanMove (`nodes_wanmove.py`: Latent Trajectory Feature Warping)
// ============================================================================

/// Warps a `[B, C, F_lat, H_lat, W_lat]` `concat_latent_image` along pixel-space or normalized
/// `[N_tracks, T_frames, 2..=3]` `(x, y[, vis])` trajectories (`comfy_extras/nodes_wanmove.py:86-130`):
/// `vae_feature[b, :, t_dst, h_dst, w_dst] = dst + (vae_feature[b, :, 0, h_src, w_src] - dst) * strength`.
#[allow(clippy::too_many_arguments)]
pub fn warp_wan_move_latent_tracks_f32(
    concat_latent: &[f32],
    b: usize,
    c: usize,
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    tracks_f32: &[f32],
    num_tracks: usize,
    t_track_frames: usize,
    coords_per_point: usize, // 2 = (x, y), 3 = (x, y, visibility)
    coords_are_normalized: bool,
    strength: f32,
) -> Vec<f32> {
    let mut out = concat_latent.to_vec();
    if num_tracks == 0 || t_track_frames == 0 || coords_per_point < 2 || f_lat == 0 {
        return out;
    }
    let hw = h_lat * w_lat;
    let fhw = f_lat * hw;
    for bi in 0..b {
        for ni in 0..num_tracks {
            let p0_base = (ni * t_track_frames) * coords_per_point;
            if p0_base + coords_per_point > tracks_f32.len() {
                break;
            }
            let x0_raw = tracks_f32[p0_base];
            let y0_raw = tracks_f32[p0_base + 1];
            let vis0 = if coords_per_point >= 3 {
                tracks_f32[p0_base + 2] > 0.5
            } else {
                true
            };
            if !vis0 {
                continue;
            }
            let (xs, ys) = if coords_are_normalized {
                (
                    (x0_raw * (w_lat as f32)).floor() as isize,
                    (y0_raw * (h_lat as f32)).floor() as isize,
                )
            } else {
                (
                    (x0_raw / 8.0).floor() as isize,
                    (y0_raw / 8.0).floor() as isize,
                )
            };
            if xs < 0 || ys < 0 || (xs as usize) >= w_lat || (ys as usize) >= h_lat {
                continue;
            }
            let (xs, ys) = (xs as usize, ys as usize);

            for fl in 1..f_lat {
                let t_src_px = if t_track_frames == f_lat {
                    fl
                } else {
                    (fl * 4).min(t_track_frames - 1)
                };
                let pt_base = (ni * t_track_frames + t_src_px) * coords_per_point;
                if pt_base + coords_per_point > tracks_f32.len() {
                    break;
                }
                if coords_per_point >= 3 && tracks_f32[pt_base + 2] <= 0.5 {
                    continue;
                }
                let xt_raw = tracks_f32[pt_base];
                let yt_raw = tracks_f32[pt_base + 1];
                let (xd, yd) = if coords_are_normalized {
                    (
                        (xt_raw * (w_lat as f32)).floor() as isize,
                        (yt_raw * (h_lat as f32)).floor() as isize,
                    )
                } else {
                    (
                        (xt_raw / 8.0).floor() as isize,
                        (yt_raw / 8.0).floor() as isize,
                    )
                };
                if xd < 0 || yd < 0 || (xd as usize) >= w_lat || (yd as usize) >= h_lat {
                    continue;
                }
                let (xd, yd) = (xd as usize, yd as usize);

                for ci in 0..c {
                    let plane_base = (bi * c + ci) * fhw;
                    let src_val = concat_latent[plane_base + ys * w_lat + xs];
                    let dst_idx = plane_base + fl * hw + yd * w_lat + xd;
                    let dst_val = out[dst_idx];
                    out[dst_idx] = dst_val + (src_val - dst_val) * strength;
                }
            }
        }
    }
    out
}
