//! MiniMax H3 32 kHz Stereo Audio VAE Decoder (`MiniMaxH3AudioVAE` + `BigVGAN`).
//.
//! Architectural highlights:
//! - Dead-subgraph elimination: skips `encoder.*`, `pre_block.*`, `mean_proj.*`, `logs_proj.*` during `decode`.
//! - Fused `dk_upsample1d_kaiser2x12_f32` + `dk_snake_f32` + replicate-padded `dk_conv1d_f32` anti-aliased SnakeBeta.
//! - Processes both stereo channels in parallel (`B = 2`) with `< 350 MiB` total VRAM!

use anyhow::{Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_f32, dk_clamp_scale_f32, dk_conv1d_f32, dk_conv_transpose1d_f32, dk_snake_f32,
    dk_upsample1d_kaiser2x12_f32,
};
use dinkster_nn::{BlobSink, BlockStreamer, ExecutionContext, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use std::path::Path;
use std::sync::Arc;

const LATENT_CHANNELS: usize = 32;
const STEREO_CHANNELS: usize = 2;
const LATENT_DIM: usize = 2048;
const INITIAL_CH: usize = 1024;
const UPSAMPLE_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
/// Waveform samples decoded from one latent step: the product of the upsample rates.
const SAMPLES_PER_STEP: usize = {
    let (mut samples, mut stage) = (1, 0);
    while stage < UPSAMPLE_RATES.len() {
        samples *= UPSAMPLE_RATES[stage];
        stage += 1;
    }
    samples
};
const UPSAMPLE_KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
const RES_KERNELS: [usize; 3] = [3, 7, 11];
const RES_DILATIONS: [usize; 3] = [1, 3, 5];

#[derive(Clone, Copy)]
struct SnakeActSpec {
    alpha_off: usize,
    beta_off: usize,
    up_filter_off: usize,
    down_filter_off: usize, // expanded [ch, 1, 12]
}

#[derive(Clone)]
struct AmpBlockSpec {
    k: usize,
    convs1: [(usize, usize); 3], // (w_off, b_off)
    convs2: [(usize, usize); 3],
    acts1: [SnakeActSpec; 3],
    acts2: [SnakeActSpec; 3],
}

fn push_tensor(st: &SafetensorsFile, b: &mut impl BlobSink, name: &str) -> Result<usize> {
    let (off, dst) = b.alloc_aligned_slice(st.meta(name)?.numel() * 4);
    if !dst.is_empty() {
        dst.copy_from_slice(bytemuck::cast_slice(&st.read_f32_vec(name)?));
    }
    Ok(off)
}

fn pack_snake_act(st: &SafetensorsFile, pfx: &str, ch: usize, b: &mut impl BlobSink) -> Result<SnakeActSpec> {
    let alpha_off = push_tensor(st, b, &format!("{pfx}.act.alpha"))?;
    let beta_off = push_tensor(st, b, &format!("{pfx}.act.beta"))?;
    let up_filter_off = push_tensor(st, b, &format!("{pfx}.upsample.filter"))?;
    let name = format!("{pfx}.downsample.lowpass.filter");
    anyhow::ensure!(st.meta(&name)?.numel() == 12, "Expected 12 filter taps in {name}");
    let (down_filter_off, dst) = b.alloc_aligned_slice(ch * 12 * 4);
    if !dst.is_empty() {
        let taps = st.read_f32_vec(&name)?;
        for channel in dst.chunks_exact_mut(12 * 4) {
            channel.copy_from_slice(bytemuck::cast_slice(&taps));
        }
    }
    Ok(SnakeActSpec {
        alpha_off,
        beta_off,
        up_filter_off,
        down_filter_off,
    })
}

unsafe fn exec_snake_act(
    x: *const f32,
    out: *mut f32,
    tmp_2x: *mut f32,
    act: &SnakeActSpec,
    blob_base: *const u8,
    ch: usize,
    lin: usize,
    stream: *mut std::ffi::c_void,
) {
    let up_f = blob_base.add(act.up_filter_off) as *const f32;
    let alpha = blob_base.add(act.alpha_off) as *const f32;
    let beta = blob_base.add(act.beta_off) as *const f32;
    let down_f = blob_base.add(act.down_filter_off) as *const f32;

    dk_upsample1d_kaiser2x12_f32(
        x,
        up_f,
        tmp_2x,
        STEREO_CHANNELS as i32,
        ch as i32,
        lin as i32,
        stream,
    );
    dk_snake_f32(
        tmp_2x,
        alpha,
        beta,
        tmp_2x,
        STEREO_CHANNELS as i32,
        ch as i32,
        (2 * lin) as i32,
        1,
        stream,
    );
    dk_conv1d_f32(
        tmp_2x,
        down_f,
        std::ptr::null(),
        out,
        STEREO_CHANNELS as i32,
        ch as i32,
        (2 * lin) as i32,
        ch as i32,
        lin as i32,
        12,
        2,
        5, // pad_left = 12 // 2 - 1 = 5
        1,
        ch as i32,
        1, // replicate pad!
        stream,
    );
}

pub struct AudioVaeDecodeResult {
    pub waveform: Vec<f32>, // [1, L_samples, 2] matching `sd.VAE.decode`
    pub shape: [usize; 3],
}

/// The decoder with its weights loaded: one block in a weight arena, which gives way to
/// other users of the device between decodes, and a workspace sized to the latent in hand.
pub struct MiniMaxAudioVaeDecoder {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    ws: ManagedWorkspace,
    l_mean: Vec<f32>,
    l_std: Vec<f32>,
    dec_in_w: usize,
    dec_in_b: usize,
    conv_pre_w: usize,
    conv_pre_b: usize,
    ups: Vec<(usize, usize)>,
    resblocks: Vec<AmpBlockSpec>,
    act_post: SnakeActSpec,
    conv_post_w: usize,
}

#[derive(Clone)]
struct AudioDecoderHeadSpec {
    dec_in_w: usize,
    dec_in_b: usize,
    conv_pre_w: usize,
    conv_pre_b: usize,
    ups: Vec<(usize, usize)>,
    resblocks: Vec<AmpBlockSpec>,
    act_post: SnakeActSpec,
    conv_post_w: usize,
}
fn pack_audio_decoder(st: &SafetensorsFile, b: &mut impl BlobSink) -> Result<AudioDecoderHeadSpec> {
    let dec_in_w = push_tensor(st, b, "dec_in_proj.weight")?;
    let dec_in_b = push_tensor(st, b, "dec_in_proj.bias")?;
    let conv_pre_w = push_tensor(st, b, "decoder.conv_pre.weight")?;
    let conv_pre_b = push_tensor(st, b, "decoder.conv_pre.bias")?;

    let mut ups = Vec::with_capacity(7);
    let mut resblocks = Vec::with_capacity(21);
    for i in 0..7 {
        let uw = push_tensor(st, b, &format!("decoder.ups.{i}.0.weight"))?;
        let ub = push_tensor(st, b, &format!("decoder.ups.{i}.0.bias"))?;
        ups.push((uw, ub));

        let ch = INITIAL_CH >> (i + 1);
        for (j, &rk) in RES_KERNELS.iter().enumerate() {
            let r_idx = i * 3 + j;
            let rpfx = format!("decoder.resblocks.{r_idx}");
            let mut convs1 = [(0usize, 0usize); 3];
            let mut convs2 = [(0usize, 0usize); 3];
            for d_i in 0..3 {
                convs1[d_i] = (
                    push_tensor(st, b, &format!("{rpfx}.convs1.{d_i}.weight"))?,
                    push_tensor(st, b, &format!("{rpfx}.convs1.{d_i}.bias"))?,
                );
                convs2[d_i] = (
                    push_tensor(st, b, &format!("{rpfx}.convs2.{d_i}.weight"))?,
                    push_tensor(st, b, &format!("{rpfx}.convs2.{d_i}.bias"))?,
                );
            }
            let acts1 = [
                pack_snake_act(st, &format!("{rpfx}.activations.0"), ch, b)?,
                pack_snake_act(st, &format!("{rpfx}.activations.2"), ch, b)?,
                pack_snake_act(st, &format!("{rpfx}.activations.4"), ch, b)?,
            ];
            let acts2 = [
                pack_snake_act(st, &format!("{rpfx}.activations.1"), ch, b)?,
                pack_snake_act(st, &format!("{rpfx}.activations.3"), ch, b)?,
                pack_snake_act(st, &format!("{rpfx}.activations.5"), ch, b)?,
            ];
            resblocks.push(AmpBlockSpec {
                k: rk,
                convs1,
                convs2,
                acts1,
                acts2,
            });
        }
    }

    let final_ch = INITIAL_CH >> 7; // 8
    let act_post = pack_snake_act(st, "decoder.activation_post", final_ch, b)?;
    let conv_post_w = push_tensor(st, b, "decoder.conv_post.weight")?;
    Ok(AudioDecoderHeadSpec {
        dec_in_w,
        dec_in_b,
        conv_pre_w,
        conv_pre_b,
        ups,
        resblocks,
        act_post,
        conv_post_w,
    })
}

impl MiniMaxAudioVaeDecoder {
    fn packed_bytes(st: &SafetensorsFile) -> Result<usize> {
        let mut layout = WindowBlobSink::measure();
        pack_audio_decoder(st, &mut layout)?;
        Ok(layout.next_offset())
    }

    /// The host layout of the decoder at `path` for a call that decodes `steps` latent steps.
    pub fn host_demand(path: &Path, steps: usize) -> Result<crate::host_demand::HostDemand> {
        anyhow::ensure!(steps > 0, "Invalid audio latent length");
        let (total, streamed, largest) =
            crate::host_layout::decoder_capacity(&[Self::packed_bytes(&SafetensorsFile::open(path)?)?]);
        // The input copy and the permuted latent, then the planar download, the
        // interleaved result and the caller's output.
        let latent = 2 * LATENT_CHANNELS * STEREO_CHANNELS * steps;
        let waveform = 3 * STEREO_CHANNELS * SAMPLES_PER_STEP * steps;
        let transient = (latent + waveform) * size_of::<f32>();
        Ok(crate::host_demand::HostDemand { total, streamed, largest, transient, ..Default::default() })
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.weights
            .host_weight_owners()
            .map(|host| host as Arc<_>)
            .collect()
    }

    pub fn load(backend: &Arc<CudaBackend>, vae_ckpt: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(vae_ckpt.as_ref())?;
        let l_mean = st.read_f32_vec("latents_mean")?;
        let l_std = st.read_f32_vec("latents_std")?;
        let audio_cap = Self::packed_bytes(&st)?;
        let (specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            vae_ckpt.as_ref(),
            "minimax_audio_vae.decoder",
            &[audio_cap],
            0,
            |st_file, _, sw| pack_audio_decoder(st_file, sw),
        )
        .context("Failed to load the MiniMax H3 audio VAE decoder")?;
        let sp = specs.into_iter().next().unwrap();
        let (dec_in_w, dec_in_b, conv_pre_w, conv_pre_b, ups, resblocks, act_post, conv_post_w) = (
            sp.dec_in_w,
            sp.dec_in_b,
            sp.conv_pre_w,
            sp.conv_pre_b,
            sp.ups,
            sp.resblocks,
            sp.act_post,
            sp.conv_post_w,
        );
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            ws: ManagedWorkspace::new(backend),
            l_mean,
            l_std,
            dec_in_w,
            dec_in_b,
            conv_pre_w,
            conv_pre_b,
            ups,
            resblocks,
            act_post,
            conv_post_w,
        })
    }

    /// Device memory the decoder holds now.
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    pub fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    /// Where the weights are now. The decoded output does not depend on it.
    pub fn weight_placement(&self) -> dinkster_nn::WeightPlacement {
        self.weights.placement()
    }

    /// Takes the weights and the workspace off the device; returns the bytes freed. The
    /// next decode puts back what it needs.
    pub fn park_to_host(&mut self) -> Result<usize> {
        Ok(self.ws.release()? + self.weights.park_to_pinned_host()?)
    }

    /// Decodes a latent `[1, 32, 2, t_aud]` to a waveform `[1, 800 * t_aud, 2]` on an explicit
    /// per-workflow `ExecutionContext` against shared `&self` weights.
    pub fn decode_with_context(
        &self,
        ctx: &mut ExecutionContext,
        latent: &[f32],
        t_aud: usize,
    ) -> Result<AudioVaeDecodeResult> {
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        let final_ch = INITIAL_CH >> 7;
        let mut z_in = vec![0.0f32; STEREO_CHANNELS * LATENT_CHANNELS * t_aud];
        for s in 0..STEREO_CHANNELS {
            for c in 0..LATENT_CHANNELS {
                let m = self.l_mean[c];
                let sd = self.l_std[c];
                for t in 0..t_aud {
                    let v = latent[(c * STEREO_CHANNELS + s) * t_aud + t];
                    z_in[(s * LATENT_CHANNELS + c) * t_aud + t] = v * sd + m;
                }
            }
        }
        let max_elems_1x = STEREO_CHANNELS
            * (2048 * t_aud)
                .max(512 * 5 * t_aud)
                .max(256 * 25 * t_aud)
                .max(8 * 800 * t_aud);
        let max_elems_2x = 2 * max_elems_1x;
        let align = |x: usize| (x + 255) & !255;
        let off_x = 0usize;
        let off_xs = align(off_x + max_elems_1x * 4);
        let off_cur = align(off_xs + max_elems_1x * 4);
        let off_xt = align(off_cur + max_elems_1x * 4);
        let off_tmp = align(off_xt + max_elems_1x * 4);
        let off_tmp2x = align(off_tmp + max_elems_1x * 4);
        let total_ws = align(off_tmp2x + max_elems_2x * 4);

        let guard = self.weights.enter_context_pass(ctx, total_ws)?;
        let held = self.weights.hold_resident()?;
        let stream = ctx.backend().compute_stream();
        ctx.ws.upload_slice(off_x, &z_in, stream)?;

        let out_len = t_aud * 800;
        let stereo_planar = unsafe {
            let ws = &ctx.ws;
            let base_u8 = held[0] as *const u8;
            let x_ptr = ws.ptr_offset(off_x) as *mut f32;
            let xs_ptr = ws.ptr_offset(off_xs) as *mut f32;
            let cur_ptr = ws.ptr_offset(off_cur) as *mut f32;
            let xt_ptr = ws.ptr_offset(off_xt) as *mut f32;
            let tmp_ptr = ws.ptr_offset(off_tmp) as *mut f32;
            let tmp2x_ptr = ws.ptr_offset(off_tmp2x) as *mut f32;

            dk_conv1d_f32(
                x_ptr,
                base_u8.add(self.dec_in_w) as *const f32,
                base_u8.add(self.dec_in_b) as *const f32,
                tmp_ptr,
                STEREO_CHANNELS as i32,
                LATENT_CHANNELS as i32,
                t_aud as i32,
                LATENT_DIM as i32,
                t_aud as i32,
                1,
                1,
                0,
                1,
                1,
                0,
                stream,
            );
            dk_conv1d_f32(
                tmp_ptr,
                base_u8.add(self.conv_pre_w) as *const f32,
                base_u8.add(self.conv_pre_b) as *const f32,
                x_ptr,
                STEREO_CHANNELS as i32,
                LATENT_DIM as i32,
                t_aud as i32,
                INITIAL_CH as i32,
                t_aud as i32,
                7,
                1,
                3,
                1,
                1,
                0,
                stream,
            );

            let mut cur_ch = INITIAL_CH;
            let mut cur_l = t_aud;
            for i in 0..7 {
                let u = UPSAMPLE_RATES[i];
                let k = UPSAMPLE_KERNELS[i];
                let next_ch = cur_ch / 2;
                let next_l = cur_l * u;
                let (uw, ub) = self.ups[i];
                dk_conv_transpose1d_f32(
                    x_ptr,
                    base_u8.add(uw) as *const f32,
                    base_u8.add(ub) as *const f32,
                    tmp_ptr,
                    STEREO_CHANNELS as i32,
                    cur_ch as i32,
                    cur_l as i32,
                    next_ch as i32,
                    next_l as i32,
                    k as i32,
                    u as i32,
                    ((k - u) / 2) as i32,
                    1,
                    1.0,
                    stream,
                );
                dinkster_hal::d2d_copy_async(
                    x_ptr as *mut _,
                    tmp_ptr as *const _,
                    STEREO_CHANNELS * next_ch * next_l * 4,
                    stream,
                )?;
                cur_ch = next_ch;
                cur_l = next_l;
                let stage_elems = STEREO_CHANNELS * cur_ch * cur_l;
                for j in 0..3 {
                    let rb = &self.resblocks[i * 3 + j];
                    dinkster_hal::d2d_copy_async(
                        cur_ptr as *mut _,
                        x_ptr as *const _,
                        stage_elems * 4,
                        stream,
                    )?;
                    for d_i in 0..3 {
                        let dil = RES_DILATIONS[d_i];
                        let pad1 = (rb.k * dil - dil) / 2;
                        let pad2 = (rb.k - 1) / 2;
                        exec_snake_act(
                            cur_ptr,
                            xt_ptr,
                            tmp2x_ptr,
                            &rb.acts1[d_i],
                            base_u8,
                            cur_ch,
                            cur_l,
                            stream,
                        );
                        let (c1w, c1b) = rb.convs1[d_i];
                        dk_conv1d_f32(
                            xt_ptr,
                            base_u8.add(c1w) as *const f32,
                            base_u8.add(c1b) as *const f32,
                            tmp_ptr,
                            STEREO_CHANNELS as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            rb.k as i32,
                            1,
                            pad1 as i32,
                            dil as i32,
                            1,
                            0,
                            stream,
                        );
                        exec_snake_act(
                            tmp_ptr,
                            xt_ptr,
                            tmp2x_ptr,
                            &rb.acts2[d_i],
                            base_u8,
                            cur_ch,
                            cur_l,
                            stream,
                        );
                        let (c2w, c2b) = rb.convs2[d_i];
                        dk_conv1d_f32(
                            xt_ptr,
                            base_u8.add(c2w) as *const f32,
                            base_u8.add(c2b) as *const f32,
                            tmp_ptr,
                            STEREO_CHANNELS as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            rb.k as i32,
                            1,
                            pad2 as i32,
                            1,
                            1,
                            0,
                            stream,
                        );
                        dk_add_inplace_f32(cur_ptr, tmp_ptr, stage_elems as i64, stream);
                    }
                    if j == 0 {
                        dinkster_hal::d2d_copy_async(
                            xs_ptr as *mut _,
                            cur_ptr as *const _,
                            stage_elems * 4,
                            stream,
                        )?;
                    } else {
                        dk_add_inplace_f32(xs_ptr, cur_ptr, stage_elems as i64, stream);
                    }
                }
                dk_clamp_scale_f32(xs_ptr, 1.0 / 3.0, -1e30, 1e30, stage_elems as i64, stream);
                dinkster_hal::d2d_copy_async(
                    x_ptr as *mut _,
                    xs_ptr as *const _,
                    stage_elems * 4,
                    stream,
                )?;
            }
            exec_snake_act(
                x_ptr, xt_ptr, tmp2x_ptr, &self.act_post, base_u8, final_ch, cur_l, stream,
            );
            dk_conv1d_f32(
                xt_ptr,
                base_u8.add(self.conv_post_w) as *const f32,
                std::ptr::null(),
                x_ptr,
                STEREO_CHANNELS as i32,
                final_ch as i32,
                cur_l as i32,
                1,
                cur_l as i32,
                7,
                1,
                3,
                1,
                1,
                0,
                stream,
            );
            dk_clamp_scale_f32(
                x_ptr,
                1.0,
                -1.0,
                1.0,
                (STEREO_CHANNELS * cur_l) as i64,
                stream,
            );
            ws.download_vec::<f32>(off_x, STEREO_CHANNELS * out_len)?
        };
        ctx.backend().sync_all()?;
        drop(held);
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();

        let mut waveform = vec![0.0f32; out_len * STEREO_CHANNELS];
        for t in 0..out_len {
            waveform[t * 2] = stereo_planar[t];
            waveform[t * 2 + 1] = stereo_planar[out_len + t];
        }
        Ok(AudioVaeDecodeResult {
            waveform,
            shape: [1, out_len, STEREO_CHANNELS],
        })
    }

    /// Decodes a latent `[1, 32, 2, t_aud]` to a waveform `[1, 800 * t_aud, 2]`.
    pub fn decode(&mut self, latent: &[f32], t_aud: usize) -> Result<AudioVaeDecodeResult> {
        if self.weights.is_parked() {
            self.weights.resume_from_pinned_host(0)?;
        }
        let held = if self.weights.in_weight_arena() {
            self.weights.hold_resident()?
        } else {
            self.weights
                .all_resident_ptrs()
                .context("the MiniMax H3 audio VAE weights are not on the device")?
        };
        let stream = self.backend.compute_stream();
        let final_ch = INITIAL_CH >> 7; // 8

        // Permute `[1, 32, 2, t_aud]` -> `[2, 32, t_aud]` and denormalize `z * std + mean`
        let mut z_in = vec![0.0f32; STEREO_CHANNELS * LATENT_CHANNELS * t_aud];
        for s in 0..STEREO_CHANNELS {
            for c in 0..LATENT_CHANNELS {
                let m = self.l_mean[c];
                let sd = self.l_std[c];
                for t in 0..t_aud {
                    let v = latent[(c * STEREO_CHANNELS + s) * t_aud + t];
                    z_in[(s * LATENT_CHANNELS + c) * t_aud + t] = v * sd + m;
                }
            }
        }


        // Max activation size across stages:
        // Stage 1: ch=256, L=25*t_aud -> 2x upsample = 2 * 256 * 50 * t_aud floats (`9.5 MB` at t_aud=93)
        // Final:   ch=8,   L=800*t_aud -> 2x upsample = 2 * 8 * 1600 * t_aud floats (`9.5 MB` at t_aud=93)
        let max_elems_1x = STEREO_CHANNELS
            * (2048 * t_aud)
                .max(512 * 5 * t_aud)
                .max(256 * 25 * t_aud)
                .max(8 * 800 * t_aud);
        let max_elems_2x = 2 * max_elems_1x;
        let align = |x: usize| (x + 255) & !255;

        let off_x = 0usize;
        let off_xs = align(off_x + max_elems_1x * 4);
        let off_cur = align(off_xs + max_elems_1x * 4);
        let off_xt = align(off_cur + max_elems_1x * 4);
        let off_tmp = align(off_xt + max_elems_1x * 4);
        let off_tmp2x = align(off_tmp + max_elems_1x * 4);
        let total_ws = align(off_tmp2x + max_elems_2x * 4);

        self.ws.fit(total_ws)?;
        let submission = self.ws.submission();
        let ws = &*submission.workspace;
        ws.upload_slice(off_x, &z_in, stream)?;

        let out_len = t_aud * 800;
        let stereo_planar = unsafe {
            let base_u8 = held[0] as *const u8;
            let x_ptr = ws.ptr_offset(off_x) as *mut f32;
            let xs_ptr = ws.ptr_offset(off_xs) as *mut f32;
            let cur_ptr = ws.ptr_offset(off_cur) as *mut f32;
            let xt_ptr = ws.ptr_offset(off_xt) as *mut f32;
            let tmp_ptr = ws.ptr_offset(off_tmp) as *mut f32;
            let tmp2x_ptr = ws.ptr_offset(off_tmp2x) as *mut f32;

            // `dec_in_proj` [2, 32, t_aud] -> `tmp_ptr` [2, 2048, t_aud]
            dk_conv1d_f32(
                x_ptr,
                base_u8.add(self.dec_in_w) as *const f32,
                base_u8.add(self.dec_in_b) as *const f32,
                tmp_ptr,
                STEREO_CHANNELS as i32,
                LATENT_CHANNELS as i32,
                t_aud as i32,
                LATENT_DIM as i32,
                t_aud as i32,
                1,
                1,
                0,
                1,
                1,
                0,
                stream,
            );

            // `conv_pre` [2, 2048, t_aud] -> `x_ptr` [2, 1024, t_aud]
            dk_conv1d_f32(
                tmp_ptr,
                base_u8.add(self.conv_pre_w) as *const f32,
                base_u8.add(self.conv_pre_b) as *const f32,
                x_ptr,
                STEREO_CHANNELS as i32,
                LATENT_DIM as i32,
                t_aud as i32,
                INITIAL_CH as i32,
                t_aud as i32,
                7,
                1,
                3,
                1,
                1,
                0,
                stream,
            );

            let mut cur_ch = INITIAL_CH;
            let mut cur_l = t_aud;

            for i in 0..7 {
                let u = UPSAMPLE_RATES[i];
                let k = UPSAMPLE_KERNELS[i];
                let next_ch = cur_ch / 2;
                let next_l = cur_l * u;
                let (uw, ub) = self.ups[i];

                dk_conv_transpose1d_f32(
                    x_ptr,
                    base_u8.add(uw) as *const f32,
                    base_u8.add(ub) as *const f32,
                    tmp_ptr,
                    STEREO_CHANNELS as i32,
                    cur_ch as i32,
                    cur_l as i32,
                    next_ch as i32,
                    next_l as i32,
                    k as i32,
                    u as i32,
                    ((k - u) / 2) as i32,
                    1,
                    1.0,
                    stream,
                );
                dinkster_hal::d2d_copy_async(
                    x_ptr as *mut _,
                    tmp_ptr as *const _,
                    STEREO_CHANNELS * next_ch * next_l * 4,
                    stream,
                )?;

                cur_ch = next_ch;
                cur_l = next_l;
                let stage_elems = STEREO_CHANNELS * cur_ch * cur_l;

                for j in 0..3 {
                    let rb = &self.resblocks[i * 3 + j];
                    dinkster_hal::d2d_copy_async(
                        cur_ptr as *mut _,
                        x_ptr as *const _,
                        stage_elems * 4,
                        stream,
                    )?;

                    for d_i in 0..3 {
                        let dil = RES_DILATIONS[d_i];
                        let pad1 = (rb.k * dil - dil) / 2;
                        let pad2 = (rb.k - 1) / 2;

                        exec_snake_act(
                            cur_ptr,
                            xt_ptr,
                            tmp2x_ptr,
                            &rb.acts1[d_i],
                            base_u8,
                            cur_ch,
                            cur_l,
                            stream,
                        );
                        let (c1w, c1b) = rb.convs1[d_i];
                        dk_conv1d_f32(
                            xt_ptr,
                            base_u8.add(c1w) as *const f32,
                            base_u8.add(c1b) as *const f32,
                            tmp_ptr,
                            STEREO_CHANNELS as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            rb.k as i32,
                            1,
                            pad1 as i32,
                            dil as i32,
                            1,
                            0,
                            stream,
                        );

                        exec_snake_act(
                            tmp_ptr,
                            xt_ptr,
                            tmp2x_ptr,
                            &rb.acts2[d_i],
                            base_u8,
                            cur_ch,
                            cur_l,
                            stream,
                        );
                        let (c2w, c2b) = rb.convs2[d_i];
                        dk_conv1d_f32(
                            xt_ptr,
                            base_u8.add(c2w) as *const f32,
                            base_u8.add(c2b) as *const f32,
                            tmp_ptr,
                            STEREO_CHANNELS as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            cur_ch as i32,
                            cur_l as i32,
                            rb.k as i32,
                            1,
                            pad2 as i32,
                            1,
                            1,
                            0,
                            stream,
                        );

                        dk_add_inplace_f32(cur_ptr, tmp_ptr, stage_elems as i64, stream);
                    }

                    if j == 0 {
                        dinkster_hal::d2d_copy_async(
                            xs_ptr as *mut _,
                            cur_ptr as *const _,
                            stage_elems * 4,
                            stream,
                        )?;
                    } else {
                        dk_add_inplace_f32(xs_ptr, cur_ptr, stage_elems as i64, stream);
                    }
                }

                dk_clamp_scale_f32(xs_ptr, 1.0 / 3.0, -1e30, 1e30, stage_elems as i64, stream);
                dinkster_hal::d2d_copy_async(
                    x_ptr as *mut _,
                    xs_ptr as *const _,
                    stage_elems * 4,
                    stream,
                )?;
            }

            // `activation_post` + `conv_post` (`bias = null`) + clamp `[-1, 1]`
            exec_snake_act(
                x_ptr, xt_ptr, tmp2x_ptr, &self.act_post, base_u8, final_ch, cur_l, stream,
            );
            dk_conv1d_f32(
                xt_ptr,
                base_u8.add(self.conv_post_w) as *const f32,
                std::ptr::null(),
                x_ptr,
                STEREO_CHANNELS as i32,
                final_ch as i32,
                cur_l as i32,
                1,
                cur_l as i32,
                7,
                1,
                3,
                1,
                1,
                0,
                stream,
            );
            dk_clamp_scale_f32(
                x_ptr,
                1.0,
                -1.0,
                1.0,
                (STEREO_CHANNELS * cur_l) as i64,
                stream,
            );

            ws.download_vec::<f32>(off_x, STEREO_CHANNELS * out_len)?
        };

        // Queued work reads the weights until it has run.
        submission.finish()?;
        drop(held);

        // Interleave `[2, out_len]` -> `[1, out_len, 2]` (`movedim(1, -1)`)
        let mut waveform = vec![0.0f32; out_len * STEREO_CHANNELS];
        for t in 0..out_len {
            waveform[t * 2] = stereo_planar[t];
            waveform[t * 2 + 1] = stereo_planar[out_len + t];
        }

        Ok(AudioVaeDecodeResult {
            waveform,
            shape: [1, out_len, STEREO_CHANNELS],
        })
    }
}

/// Loads the decoder, decodes one latent, and gives all of its device memory back.
pub fn decode_minimax_audio_vae(
    backend: &Arc<CudaBackend>,
    vae_ckpt: impl AsRef<Path>,
    latent: &[f32], // [1, 32, 2, t_aud]
    t_aud: usize,
) -> Result<AudioVaeDecodeResult> {
    MiniMaxAudioVaeDecoder::load(backend, vae_ckpt)?.decode(latent, t_aud)
}
