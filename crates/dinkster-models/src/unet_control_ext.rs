//! Generalized `ConvUNet` & `Anima` Control Extensions (`T2I-Adapter` & `ControlLLLite`):
//! - `T2IAdapterEngine`: Native NHWC `BF16` GPU runner for `SD1.5` (`unshuffle=8`, standard & `Adapter_light`)
//!   and `SDXL` (`unshuffle=16`, original & Diffusers `adapter.*` layouts), with full 2D schedule,
//!   `ControlWeights`, `ConditioningScope`, and spatial `ControlMaskVolume` support via `ControlScheduleDeviceTable`.
//! - `ControlLLLiteUnetEngine`: Native GPU `ControlLLLite` (`kohya-ss` / `Advanced-ControlNet` `lllite_unet_*`)
//!   hooking `attn1.{to_q,to_k,to_v}` and `attn2.to_q` via `UnetAttentionHook` with 2D schedule, per-block
//!   weights, `PositiveOnly` lane scoping, and soft spatial masks!
//! - `ControlLLLiteAnimaEngine`: Native GPU `Anima` DiT `ControlLLLite` v2 (`lllite_conditioning1` GroupNorm+ResBlocks+ASPP
//!   stem + `lllite_dit_blocks_*` `cond_to_film` FiLM bottleneck modules).

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, exec_groupnorm_nhwc_bf16, pack_conv2d_nhwc_bf16, pack_groupnorm_f32,
    Conv2dNhwcSpec, GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use crate::unet::{
    exec_dense_mat_bf16, exec_layernorm_bf16, pack_dense_mat, pack_layernorm_bf16, ConvUNetEngine,
    DenseMatSpec, LayerNormBf16Spec, UnetAttentionHook, UnetModulatedResidualOp,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, VmmAllocation};
use dinkster_kernels::{
    dk_avgpool2x_nhwc_bf16, dk_concat_last_dim_bf16, dk_copy_2d_strided_bf16,
    dk_nchw_to_nhwc_bf16, dk_relu_bf16,
};
use dinkster_nn::control_slots::ControlScheduleDeviceTable;
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{BlobSink, BlockStreamer, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

// ============================================================================
// 1. `T2IAdapterEngine` (`SD1.5` & `SDXL`, Standard / Diffusers / Adapter_light)
// ============================================================================

#[derive(Debug, Clone)]
struct T2IResBlockSpec {
    down_conv: Option<Conv2dNhwcSpec>,
    down_avgpool: bool,
    in_conv: Option<Conv2dNhwcSpec>,
    block1: Conv2dNhwcSpec,
    block2: Conv2dNhwcSpec,
    skep: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct T2ILightStageSpec {
    down_avgpool: bool,
    in_conv: Conv2dNhwcSpec,
    blocks: Vec<(Conv2dNhwcSpec, Conv2dNhwcSpec)>,
    out_conv: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
enum T2IArchitecture {
    Standard {
        conv_in: Conv2dNhwcSpec,
        stages: Vec<Vec<T2IResBlockSpec>>, // 4 stages
    },
    Light {
        stages: Vec<T2ILightStageSpec>, // 4 stages
    },
}

/// Zero-copy device residual pointers produced by `T2IAdapterEngine::forward_device`.
/// - For `SD1.5` (`is_xl == false`): 4 features injected into `ConvUNetEngine` `input_blocks [2, 5, 8, 11]`.
/// - For `SDXL` (`is_xl == true`): 3 features injected into `input_blocks [3, 5, 8]` + 1 into `middle_block`.
#[derive(Debug, Clone)]
pub struct T2IAdapterResidualSlots {
    pub is_xl: bool,
    pub input_block_slots: Vec<(usize, *const c_void, [usize; 4])>, // (unet_input_block_idx, bf16_nhwc_ptr, [n, h, w, c])
    pub middle_slot: Option<(*const c_void, [usize; 4])>,
}

unsafe impl Send for T2IAdapterResidualSlots {}

impl T2IAdapterResidualSlots {
    /// Converts to `(input_slots, middle_slot)` for uniform-strength scalar execution on `ConvUNetEngine`.
    pub fn to_engine_slots(
        &self,
        num_unet_input_blocks: usize,
        strength: f32,
    ) -> (
        Vec<Option<(*const c_void, f32)>>,
        Option<(*const c_void, f32)>,
    ) {
        let mut ins = vec![None; num_unet_input_blocks];
        for &(idx, ptr, _) in &self.input_block_slots {
            if idx < ins.len() {
                ins[idx] = Some((ptr, strength));
            }
        }
        let mid = self.middle_slot.map(|(ptr, _)| (ptr, strength));
        (ins, mid)
    }

    /// Attaches these `T2I-Adapter` residuals to `ConvUNetEngine` modulated by `table` (`4` block weights: stages `0..4`).
    pub fn attach_modulated_to_unet(
        &self,
        unet: &mut ConvUNetEngine,
        table: &ControlScheduleDeviceTable,
    ) {
        let mut in_ops = Vec::with_capacity(self.input_block_slots.len());
        for (stage_i, &(unet_ib_idx, ptr, shape)) in self.input_block_slots.iter().enumerate() {
            in_ops.push((
                unet_ib_idx,
                UnetModulatedResidualOp {
                    src_bf16_addr: ptr as usize,
                    src_b: shape[0],
                    table_ptr: table as *const ControlScheduleDeviceTable,
                    block_idx: stage_i,
                },
            ));
        }
        let mid_op = self
            .middle_slot
            .map(|(ptr, shape)| UnetModulatedResidualOp {
                src_bf16_addr: ptr as usize,
                src_b: shape[0],
                table_ptr: table as *const ControlScheduleDeviceTable,
                block_idx: self.input_block_slots.len(),
            });
        unet.add_modulated_residual_ops(&in_ops, mid_op, &[]);
    }
}

#[derive(Clone)]
struct PackedT2IAdapter {
    is_xl: bool,
    unshuffle: usize,
    input_channels: usize,
    cin_unshuffled: usize,
    stage_channels: [usize; 4],
    arch: T2IArchitecture,
}

pub struct T2IAdapterEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    weight_bytes: usize,
    spec: PackedT2IAdapter,
    residuals_vmm: Option<VmmAllocation>,
    residuals_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl T2IAdapterEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open T2I-Adapter {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack(st, &mut layout)?;
        let (spec, weights, weight_bytes) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "t2i_adapter",
            layout,
            |st, writer| Self::pack(st, writer),
        )?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            weight_bytes,
            spec,
            residuals_vmm: None,
            residuals_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn pack(st: &SafetensorsFile, builder: &mut impl BlobSink) -> Result<PackedT2IAdapter> {
        let is_diffusers = st.contains("adapter.body.0.resnets.0.block1.weight");
        let pfx = if is_diffusers
            || st.contains("adapter.conv_in.weight")
            || st.contains("adapter.body.0.in_conv.weight")
        {
            "adapter."
        } else {
            ""
        };

        let (arch, is_xl, unshuffle, cin_unshuffled, stage_channels) = if !is_diffusers
            && st.contains(&format!("{pfx}body.0.in_conv.weight"))
            && !st.contains(&format!("{pfx}conv_in.weight"))
        {
            // `Adapter_light` (`channels = [320, 640, 1280, 1280]`, `nums_rb = 4`, `unshuffle = 8`)
            let in0 = pack_conv2d_nhwc_bf16(st, &format!("{pfx}body.0.in_conv"), builder)?;
            let cin = in0.c_in;
            let mut stages = Vec::with_capacity(4);
            let mut chs = [0usize; 4];
            for si in 0..4 {
                let in_c = if si == 0 {
                    in0.clone()
                } else {
                    pack_conv2d_nhwc_bf16(st, &format!("{pfx}body.{si}.in_conv"), builder)?
                };
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while st.contains(&format!("{pfx}body.{si}.body.{bi}.block1.weight")) {
                    let b1 = pack_conv2d_nhwc_bf16(
                        st,
                        &format!("{pfx}body.{si}.body.{bi}.block1"),
                        builder,
                    )?;
                    let b2 = pack_conv2d_nhwc_bf16(
                        st,
                        &format!("{pfx}body.{si}.body.{bi}.block2"),
                        builder,
                    )?;
                    blks.push((b1, b2));
                    bi += 1;
                }
                let out_c =
                    pack_conv2d_nhwc_bf16(st, &format!("{pfx}body.{si}.out_conv"), builder)?;
                chs[si] = out_c.c_out;
                stages.push(T2ILightStageSpec {
                    down_avgpool: si > 0,
                    in_conv: in_c,
                    blocks: blks,
                    out_conv: out_c,
                });
            }
            (T2IArchitecture::Light { stages }, false, 8usize, cin, chs)
        } else {
            let conv_in = pack_conv2d_nhwc_bf16(st, &format!("{pfx}conv_in"), builder)?;
            let cin = conv_in.c_in;
            let c0 = conv_in.c_out;
            let xl = cin == 256 || cin == 768;
            let unshuf = if xl { 16usize } else { 8usize };
            let chs = [c0, c0 * 2, c0 * 4, c0 * 4];
            let down_stages: &[usize] = if xl { &[2] } else { &[1, 2, 3] };
            let nums_rb = 2usize;
            let mut stages = Vec::with_capacity(4);
            for si in 0..4 {
                let mut stage_rbs = Vec::with_capacity(nums_rb);
                for rj in 0..nums_rb {
                    let (rb_pfx, in_conv_pfx, down_pfx) = if is_diffusers {
                        (
                            format!("adapter.body.{si}.resnets.{rj}"),
                            if rj == 0 {
                                format!("adapter.body.{si}.in_conv")
                            } else {
                                format!("adapter.body.{si}.resnets.{rj}.in_conv")
                            },
                            format!("adapter.body.{si}.down_opt.op"),
                        )
                    } else {
                        let flat = si * nums_rb + rj;
                        (
                            format!("{pfx}body.{flat}"),
                            format!("{pfx}body.{flat}.in_conv"),
                            format!("{pfx}body.{flat}.down_opt.op"),
                        )
                    };
                    let has_down = rj == 0 && down_stages.contains(&si);
                    let down_conv = if has_down && st.contains(&format!("{down_pfx}.weight")) {
                        Some(pack_conv2d_nhwc_bf16(st, &down_pfx, builder)?)
                    } else {
                        None
                    };
                    let down_avgpool = has_down && down_conv.is_none();
                    let in_conv = if st.contains(&format!("{in_conv_pfx}.weight")) {
                        Some(pack_conv2d_nhwc_bf16(st, &in_conv_pfx, builder)?)
                    } else {
                        None
                    };
                    let block1 = pack_conv2d_nhwc_bf16(st, &format!("{rb_pfx}.block1"), builder)?;
                    let block2 = pack_conv2d_nhwc_bf16(st, &format!("{rb_pfx}.block2"), builder)?;
                    let skep = if st.contains(&format!("{rb_pfx}.skep.weight")) {
                        Some(pack_conv2d_nhwc_bf16(
                            st,
                            &format!("{rb_pfx}.skep"),
                            builder,
                        )?)
                    } else {
                        None
                    };
                    stage_rbs.push(T2IResBlockSpec {
                        down_conv,
                        down_avgpool,
                        in_conv,
                        block1,
                        block2,
                        skep,
                    });
                }
                stages.push(stage_rbs);
            }
            (
                T2IArchitecture::Standard { conv_in, stages },
                xl,
                unshuf,
                cin,
                chs,
            )
        };

        let input_channels = (cin_unshuffled / (unshuffle * unshuffle)).max(1);
        Ok(PackedT2IAdapter {
            is_xl,
            unshuffle,
            input_channels,
            cin_unshuffled,
            stage_channels,
            arch,
        })
    }

    pub fn is_xl(&self) -> bool {
        self.spec.is_xl
    }

    pub fn unshuffle_amount(&self) -> usize {
        self.spec.unshuffle
    }

    pub fn input_channels(&self) -> usize {
        self.spec.input_channels
    }

    pub fn num_modulation_blocks(&self) -> usize {
        4
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .residuals_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    /// Runs `T2I-Adapter` on an `8x` pixel hint `[n_hint, C_hint, h_lat * 8, w_lat * 8]` (`F32` on host,
    /// automatically padding / grayscale-averaging when `input_channels == 1` just like `comfy/controlnet.py:886-890`).
    pub fn forward_host_hint_f32(
        &mut self,
        hint_nchw_f32: &[f32],
        n_hint: usize,
        c_hint: usize,
        h_hint: usize,
        w_hint: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<T2IAdapterResidualSlots> {
        if [n_hint, c_hint, h_hint, w_hint, h_lat, w_lat].contains(&0) {
            bail!("T2I-Adapter requires nonempty hint and latent dimensions");
        }
        if hint_nchw_f32.len() != n_hint * c_hint * h_hint * w_hint {
            bail!(
                "T2IAdapterEngine: hint len {} != {}*{}*{}*{}",
                hint_nchw_f32.len(),
                n_hint,
                c_hint,
                h_hint,
                w_hint
            );
        }
        let u = self.spec.unshuffle;
        let target_w = ((w_lat * 8 + u - 1) / u) * u;
        let target_h = ((h_lat * 8 + u - 1) / u) * u;
        let hu = target_h / u;
        let wu = target_w / u;

        // Nearest-exact resize + optional RGB->grayscale mean (`controlnet.py:887-889`) + `nn.PixelUnshuffle(u)` Directly into NHWC `BF16`.
        let c_eff = self.spec.input_channels;
        let mut unshuf_nhwc =
            vec![bf16::from_f32(0.0); n_hint * hu * wu * self.spec.cin_unshuffled];
        for bi in 0..n_hint {
            for yh in 0..hu {
                for xw in 0..wu {
                    let dst_base = ((bi * hu + yh) * wu + xw) * self.spec.cin_unshuffled;
                    for ci in 0..c_eff {
                        for dy in 0..u {
                            let py = yh * u + dy;
                            let sy = ((py * h_hint) / target_h).min(h_hint - 1);
                            for dx in 0..u {
                                let px = xw * u + dx;
                                let sx = ((px * w_hint) / target_w).min(w_hint - 1);
                                let val = if c_eff == 1 && c_hint > 1 {
                                    let mut acc = 0.0f32;
                                    for sc in 0..c_hint {
                                        acc += hint_nchw_f32
                                            [((bi * c_hint + sc) * h_hint + sy) * w_hint + sx];
                                    }
                                    acc / (c_hint as f32)
                                } else {
                                    let sc = ci.min(c_hint - 1);
                                    hint_nchw_f32[((bi * c_hint + sc) * h_hint + sy) * w_hint + sx]
                                };
                                // PyTorch `nn.PixelUnshuffle(u)` channel order: `(ci * u + dy) * u + dx`
                                let ch_u = (ci * u + dy) * u + dx;
                                unshuf_nhwc[dst_base + ch_u] = bf16::from_f32(val);
                            }
                        }
                    }
                }
            }
        }

        let align = |v: usize| (v + 255) & !255;
        let max_c = *self.spec.stage_channels.iter().max().unwrap_or(&1280);
        let max_feat = align(n_hint * hu * wu * max_c.max(self.spec.cin_unshuffled) * 2);
        let max_im2col = align(
            (n_hint * hu * wu * 9 * max_c.max(self.spec.cin_unshuffled) * 2)
                .min(IM2COL_TILE_CAP_BYTES + 4096),
        );
        let sc_needed = max_feat * 4 + max_im2col;
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.scratch_cap < sc_needed {
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, sc_needed.max(4096))?);
            self.scratch_cap = sc_needed.max(4096);
        }

        // Compute output shapes per stage
        let mut stage_dims = [(0usize, 0usize, 0usize); 4];
        let mut ch_h = hu;
        let mut ch_w = wu;
        for si in 0..4 {
            let (conv, pool) = match &self.spec.arch {
                T2IArchitecture::Standard { stages, .. } => {
                    let first = &stages[si][0];
                    (first.down_conv.is_some(), first.down_avgpool)
                }
                T2IArchitecture::Light { stages } => (false, stages[si].down_avgpool),
            };
            // Pooling drops unmatched edges, but the UNet expects rounded-up residuals.
            if pool && (ch_h % 2 != 0 || ch_w % 2 != 0) {
                bail!("T2I-Adapter cannot pool an odd {ch_h}x{ch_w} grid at stage {si}");
            }
            if conv || pool {
                ch_h = (ch_h + 1) / 2;
                ch_w = (ch_w + 1) / 2;
            }
            stage_dims[si] = (ch_h, ch_w, self.spec.stage_channels[si]);
        }

        let mut res_offs = [0usize; 4];
        let mut res_cur = 0usize;
        for si in 0..4 {
            res_offs[si] = res_cur;
            let (sh, sw, sc) = stage_dims[si];
            res_cur += align(n_hint * sh * sw * sc * 2);
        }
        if self.residuals_cap < res_cur {
            self.residuals_vmm = None;
            self.residuals_cap = 0;
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, res_cur.max(4096))?);
            self.residuals_cap = res_cur.max(4096);
        }

        let stream = self.backend.compute_stream();
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            0,
            bytemuck::cast_slice(&unshuf_nhwc),
            stream,
        )?;

        unsafe {
            let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
            let r_base = self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8;
            let w_base = weights[0] as *const u8;
            let mut cur_buf = s_base as *mut c_void;
            let mut alt_buf = s_base.add(max_feat) as *mut c_void;
            let tmp1 = s_base.add(max_feat * 2) as *mut c_void;
            let tmp2 = s_base.add(max_feat * 3) as *mut c_void;
            let im2col = s_base.add(max_feat * 4) as *mut c_void;

            let mut cur_h = hu;
            let mut cur_w = wu;

            match &self.spec.arch {
                T2IArchitecture::Standard { conv_in, stages } => {
                    exec_conv2d_nhwc_bf16(
                        &self.backend,
                        conv_in,
                        w_base,
                        cur_buf,
                        im2col,
                        alt_buf,
                        std::ptr::null(),
                        0.0,
                        n_hint,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                    )?;
                    std::mem::swap(&mut cur_buf, &mut alt_buf);

                    for (si, rbs) in stages.iter().enumerate() {
                        for rb in rbs {
                            if let Some(dc) = &rb.down_conv {
                                let nh = (cur_h + 1) / 2;
                                let nw = (cur_w + 1) / 2;
                                exec_conv2d_nhwc_bf16(
                                    &self.backend,
                                    dc,
                                    w_base,
                                    cur_buf,
                                    im2col,
                                    alt_buf,
                                    std::ptr::null(),
                                    0.0,
                                    n_hint,
                                    cur_h,
                                    cur_w,
                                    nh,
                                    nw,
                                    2,
                                    2,
                                    1,
                                    1,
                                )?;
                                std::mem::swap(&mut cur_buf, &mut alt_buf);
                                cur_h = nh;
                                cur_w = nw;
                            } else if rb.down_avgpool {
                                dk_avgpool2x_nhwc_bf16(
                                    cur_buf,
                                    alt_buf,
                                    n_hint as i32,
                                    cur_h as i32,
                                    cur_w as i32,
                                    rb.in_conv
                                        .as_ref()
                                        .map(|c| c.c_in)
                                        .unwrap_or(rb.block1.c_in)
                                        as i32,
                                    stream,
                                );
                                std::mem::swap(&mut cur_buf, &mut alt_buf);
                                cur_h /= 2;
                                cur_w /= 2;
                            }
                            if let Some(ic) = &rb.in_conv {
                                let p = (ic.kh / 2) as i32;
                                exec_conv2d_nhwc_bf16(
                                    &self.backend,
                                    ic,
                                    w_base,
                                    cur_buf,
                                    im2col,
                                    alt_buf,
                                    std::ptr::null(),
                                    0.0,
                                    n_hint,
                                    cur_h,
                                    cur_w,
                                    cur_h,
                                    cur_w,
                                    1,
                                    1,
                                    p,
                                    p,
                                )?;
                                std::mem::swap(&mut cur_buf, &mut alt_buf);
                            }
                            let p1 = (rb.block1.kh / 2) as i32;
                            exec_conv2d_nhwc_bf16(
                                &self.backend,
                                &rb.block1,
                                w_base,
                                cur_buf,
                                im2col,
                                tmp1,
                                std::ptr::null(),
                                0.0,
                                n_hint,
                                cur_h,
                                cur_w,
                                cur_h,
                                cur_w,
                                1,
                                1,
                                p1,
                                p1,
                            )?;
                            dk_relu_bf16(
                                tmp1,
                                tmp1,
                                (n_hint * cur_h * cur_w * rb.block1.c_out) as i64,
                                stream,
                            );
                            let skip_ptr = if let Some(sk) = &rb.skep {
                                let ps = (sk.kh / 2) as i32;
                                exec_conv2d_nhwc_bf16(
                                    &self.backend,
                                    sk,
                                    w_base,
                                    cur_buf,
                                    im2col,
                                    tmp2,
                                    std::ptr::null(),
                                    0.0,
                                    n_hint,
                                    cur_h,
                                    cur_w,
                                    cur_h,
                                    cur_w,
                                    1,
                                    1,
                                    ps,
                                    ps,
                                )?;
                                tmp2 as *const c_void
                            } else {
                                cur_buf as *const c_void
                            };
                            let p2 = (rb.block2.kh / 2) as i32;
                            exec_conv2d_nhwc_bf16(
                                &self.backend,
                                &rb.block2,
                                w_base,
                                tmp1,
                                im2col,
                                alt_buf,
                                skip_ptr,
                                1.0,
                                n_hint,
                                cur_h,
                                cur_w,
                                cur_h,
                                cur_w,
                                1,
                                1,
                                p2,
                                p2,
                            )?;
                            std::mem::swap(&mut cur_buf, &mut alt_buf);
                        }
                        let stage_bytes = n_hint * cur_h * cur_w * self.spec.stage_channels[si] * 2;
                        dinkster_hal::d2d_copy_async(
                            r_base.add(res_offs[si]) as *mut c_void,
                            cur_buf,
                            stage_bytes,
                            stream,
                        )?;
                    }
                }
                T2IArchitecture::Light { stages } => {
                    for (si, stg) in stages.iter().enumerate() {
                        if stg.down_avgpool {
                            dk_avgpool2x_nhwc_bf16(
                                cur_buf,
                                alt_buf,
                                n_hint as i32,
                                cur_h as i32,
                                cur_w as i32,
                                stg.in_conv.c_in as i32,
                                stream,
                            );
                            std::mem::swap(&mut cur_buf, &mut alt_buf);
                            cur_h /= 2;
                            cur_w /= 2;
                        }
                        exec_conv2d_nhwc_bf16(
                            &self.backend,
                            &stg.in_conv,
                            w_base,
                            cur_buf,
                            im2col,
                            alt_buf,
                            std::ptr::null(),
                            0.0,
                            n_hint,
                            cur_h,
                            cur_w,
                            cur_h,
                            cur_w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                        std::mem::swap(&mut cur_buf, &mut alt_buf);
                        for (b1, b2) in &stg.blocks {
                            exec_conv2d_nhwc_bf16(
                                &self.backend,
                                b1,
                                w_base,
                                cur_buf,
                                im2col,
                                tmp1,
                                std::ptr::null(),
                                0.0,
                                n_hint,
                                cur_h,
                                cur_w,
                                cur_h,
                                cur_w,
                                1,
                                1,
                                1,
                                1,
                            )?;
                            dk_relu_bf16(
                                tmp1,
                                tmp1,
                                (n_hint * cur_h * cur_w * b1.c_out) as i64,
                                stream,
                            );
                            exec_conv2d_nhwc_bf16(
                                &self.backend,
                                b2,
                                w_base,
                                tmp1,
                                im2col,
                                alt_buf,
                                cur_buf,
                                1.0,
                                n_hint,
                                cur_h,
                                cur_w,
                                cur_h,
                                cur_w,
                                1,
                                1,
                                1,
                                1,
                            )?;
                            std::mem::swap(&mut cur_buf, &mut alt_buf);
                        }
                        exec_conv2d_nhwc_bf16(
                            &self.backend,
                            &stg.out_conv,
                            w_base,
                            cur_buf,
                            im2col,
                            alt_buf,
                            std::ptr::null(),
                            0.0,
                            n_hint,
                            cur_h,
                            cur_w,
                            cur_h,
                            cur_w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                        std::mem::swap(&mut cur_buf, &mut alt_buf);
                        let stage_bytes = n_hint * cur_h * cur_w * self.spec.stage_channels[si] * 2;
                        dinkster_hal::d2d_copy_async(
                            r_base.add(res_offs[si]) as *mut c_void,
                            cur_buf,
                            stage_bytes,
                            stream,
                        )?;
                    }
                }
            }

            let ptr_at = |si: usize| -> (*const c_void, [usize; 4]) {
                let (sh, sw, sc) = stage_dims[si];
                (
                    r_base.add(res_offs[si]) as *const c_void,
                    [n_hint, sh, sw, sc],
                )
            };
            if self.spec.is_xl {
                let (p0, s0) = ptr_at(0);
                let (p1, s1) = ptr_at(1);
                let (p2, s2) = ptr_at(2);
                let (p3, s3) = ptr_at(3);
                Ok(T2IAdapterResidualSlots {
                    is_xl: true,
                    input_block_slots: vec![(3, p0, s0), (5, p1, s1), (8, p2, s2)],
                    middle_slot: Some((p3, s3)),
                })
            } else {
                let (p0, s0) = ptr_at(0);
                let (p1, s1) = ptr_at(1);
                let (p2, s2) = ptr_at(2);
                let (p3, s3) = ptr_at(3);
                Ok(T2IAdapterResidualSlots {
                    is_xl: false,
                    input_block_slots: vec![(2, p0, s0), (5, p1, s1), (8, p2, s2), (11, p3, s3)],
                    middle_slot: None,
                })
            }
        }
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "t2i_adapter",
            self.weight_bytes,
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            Vec::new(),
        )
    }
}

impl ParkableStage for T2IAdapterEngine {
    fn stage_name(&self) -> &str {
        "t2i_adapter"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.residuals_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.residuals_cap = 0;
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// ============================================================================
// 2. `ControlLLLiteUnetEngine` (`SDXL` / `SD1.5` `lllite_unet_*`)
// ============================================================================

#[derive(Debug, Clone)]
struct LlliteUnetModuleSpec {
    in_dim: usize,
    cond_emb_dim: usize,
    mlp_dim: usize,
    cond_convs: Vec<Conv2dNhwcSpec>, // [conv0 (4x4 s4), conv1 (2x2 s2 or 4x4 s4), optional conv2 (2x2 s2)]
    down: DenseMatSpec,
    mid: DenseMatSpec,
    up: DenseMatSpec,
}

#[derive(Default, Clone)]
struct LlliteBlockTargets {
    block_weight_idx: usize,
    attn1_q: Option<usize>,
    attn1_k: Option<usize>,
    attn1_v: Option<usize>,
    attn2_q: Option<usize>,
}

pub struct ControlLLLiteUnetEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    modules: Vec<(String, LlliteUnetModuleSpec)>,
    name_to_idx: HashMap<String, usize>,
    bound_blocks: Vec<LlliteBlockTargets>, // indexed by `ctx_kv_slot`
    num_bound_blocks: usize,
    cond_vmm: Option<VmmAllocation>,
    cond_cap: usize,
    cond_offsets: Vec<(usize, usize, usize, usize)>, // (byte_off, n_hint, h_cx, w_cx) per module
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    active_table_ptr: *const ControlScheduleDeviceTable,
}

unsafe impl Send for ControlLLLiteUnetEngine {}

impl ControlLLLiteUnetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open ControlLLLite {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack(st, &mut layout)?;
        let (modules, weights, _) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "controllllite_unet",
            layout,
            |st, writer| Self::pack(st, writer),
        )?;
        let name_to_idx = modules
            .iter()
            .enumerate()
            .map(|(i, (name, _))| (name.clone(), i))
            .collect();
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            modules,
            name_to_idx,
            bound_blocks: Vec::new(),
            num_bound_blocks: 0,
            cond_vmm: None,
            cond_cap: 0,
            cond_offsets: Vec::new(),
            scratch_vmm: None,
            scratch_cap: 0,
            active_table_ptr: std::ptr::null(),
        })
    }

    fn pack(
        st: &SafetensorsFile,
        builder: &mut impl BlobSink,
    ) -> Result<Vec<(String, LlliteUnetModuleSpec)>> {
        let mut mod_names: Vec<String> = st
            .tensor_names()
            .filter_map(|k| {
                k.strip_suffix(".conditioning1.0.weight")
                    .map(str::to_string)
            })
            .collect();
        mod_names.sort();
        mod_names.dedup();
        if mod_names.is_empty() {
            bail!(
                "ControlLLLiteUnetEngine: no `*.conditioning1.0.weight` modules in {}",
                st.path().display()
            );
        }

        let mut modules = Vec::with_capacity(mod_names.len());

        for name in mod_names {
            let c0 = pack_conv2d_nhwc_bf16(st, &format!("{name}.conditioning1.0"), builder)?;
            let c2 = pack_conv2d_nhwc_bf16(st, &format!("{name}.conditioning1.2"), builder)?;
            let mut cond_convs = vec![c0, c2];
            if st.contains(&format!("{name}.conditioning1.4.weight")) {
                cond_convs.push(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{name}.conditioning1.4"),
                    builder,
                )?);
            }
            let cond_emb_dim = cond_convs.last().unwrap().c_out;
            // Note: `down.0`, `mid.0`, `up.0` are either Linear `[out, in]` or 1x1 Conv2d `[out, in, 1, 1]`
            let mut pack_1x1_or_lin = |sub: &str| -> Result<DenseMatSpec> {
                let wk = format!("{name}.{sub}.weight");
                let m = st.meta(&wk)?;
                if m.shape.len() == 2 {
                    pack_dense_mat(st, &format!("{name}.{sub}"), builder)
                } else if m.shape.len() == 4 && m.shape[2] == 1 && m.shape[3] == 1 {
                    let c = pack_conv2d_nhwc_bf16(st, &format!("{name}.{sub}"), builder)?;
                    Ok(DenseMatSpec {
                        in_features: c.c_in,
                        out_features: c.c_out,
                        w_bf16_off: c.w_bf16_off,
                        bias_f32_off: c.bias_f32_off,
                    })
                } else {
                    bail!("Unsupported LLLite {wk} shape {:?}", m.shape)
                }
            };
            let down = pack_1x1_or_lin("down.0")?;
            let mid = pack_1x1_or_lin("mid.0")?;
            let up = pack_1x1_or_lin("up.0")?;
            modules.push((
                name,
                LlliteUnetModuleSpec {
                    in_dim: down.in_features,
                    cond_emb_dim,
                    mlp_dim: down.out_features,
                    cond_convs,
                    down,
                    mid,
                    up,
                },
            ));
        }

        Ok(modules)
    }

    pub fn num_modules(&self) -> usize {
        self.modules.len()
    }

    pub fn num_modulation_blocks(&self) -> usize {
        self.num_bound_blocks.max(1)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .cond_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    /// Binds module names to `unet`'s `BasicTransformerBlock` `ctx_kv_slot` indices (O(1) runtime lookup).
    pub fn bind_to_unet(&mut self, unet: &ConvUNetEngine) {
        let descs = unet.transformer_block_descriptors();
        let max_slot = descs.iter().map(|d| d.0 + 1).max().unwrap_or(0);
        let mut bound = vec![LlliteBlockTargets::default(); max_slot];
        let mut bw_idx = 0usize;
        for (slot, _dim, _cdim, _ds, pfx) in descs {
            let a1q = self.name_to_idx.get(&format!("{pfx}_attn1_to_q")).copied();
            let a1k = self.name_to_idx.get(&format!("{pfx}_attn1_to_k")).copied();
            let a1v = self.name_to_idx.get(&format!("{pfx}_attn1_to_v")).copied();
            let a2q = self.name_to_idx.get(&format!("{pfx}_attn2_to_q")).copied();
            if a1q.is_some() || a1k.is_some() || a1v.is_some() || a2q.is_some() {
                bound[slot] = LlliteBlockTargets {
                    block_weight_idx: bw_idx,
                    attn1_q: a1q,
                    attn1_k: a1k,
                    attn1_v: a1v,
                    attn2_q: a2q,
                };
                bw_idx += 1;
            }
        }
        self.bound_blocks = bound;
        self.num_bound_blocks = bw_idx.max(1);
    }

    /// Encodes an RGB hint for reuse until parking. The caller owns the hint and must
    /// prepare it again after parking, as the unified UNet does on its next active step.
    pub fn prepare_conditioning_f32(
        &mut self,
        unet: &ConvUNetEngine,
        hint_01_nchw_f32: &[f32],
        n_hint: usize,
        c_hint: usize,
        h_hint: usize,
        w_hint: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        if self.bound_blocks.is_empty() {
            self.bind_to_unet(unet);
        }
        if [n_hint, c_hint, h_hint, w_hint, h_lat, w_lat].contains(&0) {
            bail!("ControlLLLite requires nonempty hint and latent dimensions");
        }
        if hint_01_nchw_f32.len() != n_hint * c_hint * h_hint * w_hint {
            bail!(
                "ControlLLLiteUnetEngine: hint len {} != {}*{}*{}*{}",
                hint_01_nchw_f32.len(),
                n_hint,
                c_hint,
                h_hint,
                w_hint
            );
        }

        // Compute `div2` (`in_dim != 1280`, i.e. `ds = 2` -> `8x` hint divided by `4*4 = 16` -> `h_lat/2, w_lat/2`)
        // and `div4` (`in_dim == 1280`, i.e. `ds = 4` -> `8x` hint divided by `4*4*2 = 32` -> `h_lat/4, w_lat/4`)
        let h_lat_d2 = ((h_lat + 1) / 2) * 2;
        let w_lat_d2 = ((w_lat + 1) / 2) * 2;
        let h_lat_d4 = ((h_lat + 3) / 4) * 4;
        let w_lat_d4 = ((w_lat + 3) / 4) * 4;

        let build_scaled_nhwc = |th: usize, tw: usize| -> Vec<bf16> {
            let mut out = vec![bf16::from_f32(0.0); n_hint * th * tw * 3];
            for bi in 0..n_hint {
                for y in 0..th {
                    let sy = ((y * h_hint) / th).min(h_hint - 1);
                    for x in 0..tw {
                        let sx = ((x * w_hint) / tw).min(w_hint - 1);
                        let d_off = ((bi * th + y) * tw + x) * 3;
                        for ci in 0..3 {
                            let sc = ci.min(c_hint - 1);
                            let v01 =
                                hint_01_nchw_f32[((bi * c_hint + sc) * h_hint + sy) * w_hint + sx];
                            out[d_off + ci] = bf16::from_f32(v01 * 2.0 - 1.0);
                        }
                    }
                }
            }
            out
        };

        let hint_d2 = build_scaled_nhwc(h_lat_d2 * 8, w_lat_d2 * 8);
        let hint_d4 = if h_lat_d4 != h_lat_d2 || w_lat_d4 != w_lat_d2 {
            Some(build_scaled_nhwc(h_lat_d4 * 8, w_lat_d4 * 8))
        } else {
            None
        };

        let align = |v: usize| (v + 255) & !255;
        let mut total_cond_bytes = 0usize;
        let mut offsets = Vec::with_capacity(self.modules.len());
        let mut max_c_emb = 32usize;
        let mut max_mlp = 64usize;
        let mut max_in_dim = 1280usize;
        for (_, m) in &self.modules {
            let (mut ch, mut cw) = if m.in_dim == 1280 {
                (h_lat_d4 * 8, w_lat_d4 * 8)
            } else {
                (h_lat_d2 * 8, w_lat_d2 * 8)
            };
            for cv in &m.cond_convs {
                ch /= cv.kh;
                cw /= cv.kw;
            }
            offsets.push((total_cond_bytes, n_hint, ch, cw));
            total_cond_bytes += align(n_hint * ch * cw * m.cond_emb_dim * 2);
            max_c_emb = max_c_emb.max(m.cond_emb_dim);
            max_mlp = max_mlp.max(m.mlp_dim);
            max_in_dim = max_in_dim.max(m.in_dim);
        }

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        self.cond_offsets.clear();
        if self.cond_cap < total_cond_bytes {
            self.cond_vmm = None;
            self.cond_cap = 0;
            self.cond_vmm = Some(VmmAllocation::alloc(
                &self.backend,
                total_cond_bytes.max(4096),
            )?);
            self.cond_cap = total_cond_bytes.max(4096);
        }

        let max_hp = h_lat_d4.max(h_lat_d2) * 8;
        let max_wp = w_lat_d4.max(w_lat_d2) * 8;
        let hint_buf_bytes = align(n_hint * max_hp * max_wp * 3 * 2);
        let stage_buf_bytes = align(n_hint * (max_hp / 4) * (max_wp / 4) * max_c_emb * 2);
        let im2col_bytes = align(
            (n_hint * (max_hp / 4) * (max_wp / 4) * 16 * max_c_emb * 2)
                .min(IM2COL_TILE_CAP_BYTES + 4096),
        );
        // Runtime hook scratch for max `(n * S_max * (max_mlp + max_c_emb).max(max_in_dim))` across up to 8 batch lanes:
        let max_runtime_rows = (n_hint.max(4)) * h_lat * w_lat;
        let rt_scratch = align(max_runtime_rows * max_in_dim * 2) * 2
            + align(max_runtime_rows * (max_mlp + max_c_emb) * 2) * 2;
        let sc_needed = (hint_buf_bytes * 2 + stage_buf_bytes * 2 + im2col_bytes).max(rt_scratch);
        if self.scratch_cap < sc_needed {
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, sc_needed.max(65536))?);
            self.scratch_cap = sc_needed.max(65536);
        }

        let stream = self.backend.compute_stream();
        let sc_vmm = self.scratch_vmm.as_ref().unwrap();
        sc_vmm.copy_from_host_async(0, bytemuck::cast_slice(&hint_d2), stream)?;
        if let Some(ref hd4) = hint_d4 {
            sc_vmm.copy_from_host_async(hint_buf_bytes, bytemuck::cast_slice(hd4), stream)?;
        }

        unsafe {
            let s_base = sc_vmm.as_ptr() as *mut u8;
            let c_base = self.cond_vmm.as_ref().unwrap().as_ptr() as *mut u8;
            let w_base = weights[0] as *const u8;
            let buf_a = s_base.add(hint_buf_bytes * 2) as *mut c_void;
            let buf_b = s_base.add(hint_buf_bytes * 2 + stage_buf_bytes) as *mut c_void;
            let im2col = s_base.add(hint_buf_bytes * 2 + stage_buf_bytes * 2) as *mut c_void;

            for (mi, (_, m)) in self.modules.iter().enumerate() {
                let (src_ptr, mut ch, mut cw) = if m.in_dim == 1280 && hint_d4.is_some() {
                    (
                        s_base.add(hint_buf_bytes) as *const c_void,
                        h_lat_d4 * 8,
                        w_lat_d4 * 8,
                    )
                } else {
                    (s_base as *const c_void, h_lat_d2 * 8, w_lat_d2 * 8)
                };
                let (dst_off, _, _, _) = offsets[mi];
                let mut cur_in = src_ptr;
                let mut cur_out = buf_a;
                let mut alt_out = buf_b;
                for (ci, cv) in m.cond_convs.iter().enumerate() {
                    let nh = ch / cv.kh;
                    let nw = cw / cv.kw;
                    let is_last = ci + 1 == m.cond_convs.len();
                    let out_p = if is_last {
                        c_base.add(dst_off) as *mut c_void
                    } else {
                        cur_out
                    };
                    exec_conv2d_nhwc_bf16(
                        &self.backend,
                        cv,
                        w_base,
                        cur_in,
                        im2col,
                        out_p,
                        std::ptr::null(),
                        0.0,
                        n_hint,
                        ch,
                        cw,
                        nh,
                        nw,
                        cv.kh,
                        cv.kw,
                        0,
                        0,
                    )?;
                    if !is_last {
                        dk_relu_bf16(out_p, out_p, (n_hint * nh * nw * cv.c_out) as i64, stream);
                        cur_in = out_p as *const c_void;
                        std::mem::swap(&mut cur_out, &mut alt_out);
                    }
                    ch = nh;
                    cw = nw;
                }
            }
        }
        self.cond_offsets = offsets;
        Ok(())
    }

    pub fn set_schedule_table(&mut self, table: &ControlScheduleDeviceTable) {
        self.active_table_ptr = table as *const ControlScheduleDeviceTable;
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_one_module(
        &mut self,
        backend: &CudaBackend,
        mod_idx: usize,
        block_weight_idx: usize,
        x_in_bf16: *const c_void,
        dst_bf16: *mut c_void,
        dst_s_stride: usize,
        dst_col_off: usize,
        n: usize,
        h: usize,
        w: usize,
        b_lanes: usize,
        video_frames: usize,
    ) -> Result<()> {
        if self.active_table_ptr.is_null() || mod_idx >= self.modules.len() {
            return Ok(());
        }
        let s = h * w;
        let rows = n * s;
        let (_, ref m) = self.modules[mod_idx];
        let &(c_off, n_hint, h_cx, w_cx) = self
            .cond_offsets
            .get(mod_idx)
            .context("Prepare ControlLLLite conditioning before using the attention hook")?;
        if (h_cx, w_cx) != (h, w) {
            bail!("ControlLLLite conditioning is {h_cx}x{w_cx}, expected {h}x{w}");
        }

        let align = |v: usize| (v + 255) & !255;
        let b_down = align(rows * m.mlp_dim * 2);
        let b_cat = align(rows * (m.cond_emb_dim + m.mlp_dim) * 2);
        let b_up = align(rows * m.in_dim * 2);
        let b_tmp = align(rows * m.in_dim * 2);
        let needed = b_down + b_cat + b_up + b_tmp;
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.scratch_cap < needed {
            backend.sync_compute()?;
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed.max(65536))?);
            self.scratch_cap = needed.max(65536);
        }

        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let down_ptr = s_base as *mut c_void;
        let cat_ptr = s_base.add(b_down) as *mut c_void;
        let up_ptr = s_base.add(b_down + b_cat) as *mut c_void;
        let tmp_ptr = s_base.add(b_down + b_cat + b_up) as *mut c_void;
        let w_base = weights[0] as *const u8;
        let c_base = self.cond_vmm.as_ref().unwrap().as_ptr() as *const u8;
        let stream = backend.compute_stream();

        // 1. `down_act = ReLU(down(x))` `[rows, mlp_dim]`
        exec_dense_mat_bf16(
            backend,
            &m.down,
            w_base,
            x_in_bf16,
            down_ptr,
            std::ptr::null(),
            0.0,
            rows,
        )?;
        dk_relu_bf16(down_ptr, down_ptr, (rows * m.mlp_dim) as i64, stream);

        // 2. Broadcast `cx [n_hint, s, cond_emb_dim]` to `[n, s, cond_emb_dim]` and concat `[cx, down_act]` (`control_lllite.py:247`)
        let cx_ptr = c_base.add(c_off) as *const c_void;
        let cx_expanded = if n_hint == n {
            cx_ptr
        } else {
            let chunk_elems = n_hint * s * m.cond_emb_dim;
            let reps = (n + n_hint - 1) / n_hint;
            for r in 0..reps {
                let take_b = (n - r * n_hint).min(n_hint);
                dinkster_hal::d2d_copy_async(
                    (tmp_ptr as *mut u8).add(r * chunk_elems * 2) as *mut c_void,
                    cx_ptr,
                    take_b * s * m.cond_emb_dim * 2,
                    stream,
                )?;
            }
            tmp_ptr as *const c_void
        };
        dk_concat_last_dim_bf16(
            cx_expanded,
            m.cond_emb_dim as i32,
            down_ptr,
            m.mlp_dim as i32,
            cat_ptr,
            rows as i64,
            stream,
        );

        // 3. `mid_act = ReLU(mid(cat))` -> `delta = up(mid_act)` `[rows, in_dim]`
        exec_dense_mat_bf16(
            backend,
            &m.mid,
            w_base,
            cat_ptr,
            down_ptr,
            std::ptr::null(),
            0.0,
            rows,
        )?;
        dk_relu_bf16(down_ptr, down_ptr, (rows * m.mlp_dim) as i64, stream);
        exec_dense_mat_bf16(
            backend,
            &m.up,
            w_base,
            down_ptr,
            up_ptr,
            std::ptr::null(),
            0.0,
            rows,
        )?;

        // 4. Modulate `up_ptr [n, s, in_dim]` via `ControlScheduleDeviceTable` and accumulate into `dst_bf16`.
        let table = &*self.active_table_ptr;
        let f_eff = video_frames.max(1);
        if dst_s_stride == m.in_dim && dst_col_off == 0 {
            table.accumulate_into_bf16(
                up_ptr,
                f_eff * s * m.in_dim,
                dst_bf16,
                f_eff * s * m.in_dim,
                0,
                block_weight_idx,
                b_lanes,
                b_lanes,
                f_eff,
                h,
                w,
                m.in_dim,
                true,
            );
        } else {
            // Interleaved `[rows, 3 * dim]` destination (`attn1_qkv`): copy target slice -> `tmp_ptr`, accumulate modulated residual, scatter back!
            dk_copy_2d_strided_bf16(
                (dst_bf16 as *const u8).add(dst_col_off * 2) as *const c_void,
                (s * dst_s_stride) as i64,
                dst_s_stride as i64,
                tmp_ptr,
                (s * m.in_dim) as i64,
                m.in_dim as i64,
                n as i32,
                s as i32,
                m.in_dim as i32,
                stream,
            );
            table.accumulate_into_bf16(
                up_ptr,
                f_eff * s * m.in_dim,
                tmp_ptr,
                f_eff * s * m.in_dim,
                0,
                block_weight_idx,
                b_lanes,
                b_lanes,
                f_eff,
                h,
                w,
                m.in_dim,
                true,
            );
            dk_copy_2d_strided_bf16(
                tmp_ptr,
                (s * m.in_dim) as i64,
                m.in_dim as i64,
                (dst_bf16 as *mut u8).add(dst_col_off * 2) as *mut c_void,
                (s * dst_s_stride) as i64,
                dst_s_stride as i64,
                n as i32,
                s as i32,
                m.in_dim as i32,
                stream,
            );
        }
        Ok(())
    }
}

impl UnetAttentionHook for ControlLLLiteUnetEngine {
    unsafe fn mod_attn1_qkv(
        &mut self,
        backend: &CudaBackend,
        blk_slot: usize,
        norm1_in_bf16: *const c_void,
        qkv_interleaved_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        dim: usize,
        b_lanes: usize,
        video_frames: usize,
    ) -> Result<()> {
        let Some(t) = self.bound_blocks.get(blk_slot).cloned() else {
            return Ok(());
        };
        if let Some(mi) = t.attn1_q {
            self.eval_one_module(
                backend,
                mi,
                t.block_weight_idx,
                norm1_in_bf16,
                qkv_interleaved_bf16,
                3 * dim,
                0,
                n,
                h,
                w,
                b_lanes,
                video_frames,
            )?;
        }
        if let Some(mi) = t.attn1_k {
            self.eval_one_module(
                backend,
                mi,
                t.block_weight_idx,
                norm1_in_bf16,
                qkv_interleaved_bf16,
                3 * dim,
                dim,
                n,
                h,
                w,
                b_lanes,
                video_frames,
            )?;
        }
        if let Some(mi) = t.attn1_v {
            self.eval_one_module(
                backend,
                mi,
                t.block_weight_idx,
                norm1_in_bf16,
                qkv_interleaved_bf16,
                3 * dim,
                2 * dim,
                n,
                h,
                w,
                b_lanes,
                video_frames,
            )?;
        }
        Ok(())
    }

    unsafe fn mod_attn2_q_and_kv(
        &mut self,
        backend: &CudaBackend,
        blk_slot: usize,
        norm2_in_bf16: *const c_void,
        q_bf16: *mut c_void,
        _ctx_in_bf16: *const c_void,
        _k_ctx_bf16: *const c_void,
        _v_ctx_bf16: *const c_void,
        n: usize,
        h: usize,
        w: usize,
        dim: usize,
        _b_ctx: usize,
        _l_ctx: usize,
        _context_dim: usize,
        b_lanes: usize,
        video_frames: usize,
    ) -> Result<Option<(*const c_void, *const c_void)>> {
        if let Some(t) = self.bound_blocks.get(blk_slot).cloned() {
            if let Some(mi) = t.attn2_q {
                self.eval_one_module(
                    backend,
                    mi,
                    t.block_weight_idx,
                    norm2_in_bf16,
                    q_bf16,
                    dim,
                    0,
                    n,
                    h,
                    w,
                    b_lanes,
                    video_frames,
                )?;
            }
        }
        Ok(None)
    }
}

impl ParkableStage for ControlLLLiteUnetEngine {
    fn stage_name(&self) -> &str {
        "controllllite_unet"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        self.cond_offsets.clear();
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.cond_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.cond_cap = 0;
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// ============================================================================
// 3. `ControlLLLiteAnimaEngine` (`Anima` DiT v2 `lllite_conditioning1` + FiLM)
// ============================================================================

#[derive(Debug, Clone)]
struct AnimaLlliteResBlockSpec {
    norm1: GroupNormSpec,
    conv1: Conv2dNhwcSpec,
    norm2: GroupNormSpec,
    conv2: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
pub struct AnimaLlliteModuleSpec {
    pub in_dim: usize,
    pub cond_emb_dim: usize,
    pub mlp_dim: usize,
    pub depth_embed_bf16_off: usize,
    pub down: DenseMatSpec,
    pub mid: DenseMatSpec,
    pub cond_to_film: DenseMatSpec,
    pub up: DenseMatSpec,
}

fn anima_group_count(channels: usize) -> usize {
    let mut g = 8usize;
    while g > 1 && channels % g != 0 {
        g /= 2;
    }
    g
}

#[derive(Clone)]
struct PackedAnimaControl {
    cond_in_channels: usize,
    cond_dim: usize,
    cond_emb_dim: usize,
    model_dim: usize,
    block_count: usize,
    conv1: Conv2dNhwcSpec,
    norm1: GroupNormSpec,
    conv2: Conv2dNhwcSpec,
    norm2: GroupNormSpec,
    conv3: Conv2dNhwcSpec,
    norm3: GroupNormSpec,
    resblocks: Vec<AnimaLlliteResBlockSpec>,
    proj: Conv2dNhwcSpec,
    out_norm: LayerNormBf16Spec,
    modules: HashMap<(usize, String), AnimaLlliteModuleSpec>,
}

pub struct ControlLLLiteAnimaEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    spec: PackedAnimaControl,
    cond_vmm: Option<VmmAllocation>,
    cond_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl ControlLLLiteAnimaEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Anima ControlLLLite {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack(st, &mut layout)?;
        let (spec, weights, _) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "controllllite_anima",
            layout,
            |st, writer| Self::pack(st, writer),
        )?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            spec,
            cond_vmm: None,
            cond_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn pack(st: &SafetensorsFile, builder: &mut impl BlobSink) -> Result<PackedAnimaControl> {
        let conv1 = pack_conv2d_nhwc_bf16(st, "lllite_conditioning1.conv1", builder)?;
        let half_dim = conv1.c_out;
        let cond_in_channels = conv1.c_in;
        let norm1 = pack_groupnorm_f32(
            st,
            "lllite_conditioning1.norm1",
            anima_group_count(half_dim),
            1e-5,
            builder,
        )?;
        let conv2 = pack_conv2d_nhwc_bf16(st, "lllite_conditioning1.conv2", builder)?;
        let norm2 = pack_groupnorm_f32(
            st,
            "lllite_conditioning1.norm2",
            anima_group_count(half_dim),
            1e-5,
            builder,
        )?;
        let conv3 = pack_conv2d_nhwc_bf16(st, "lllite_conditioning1.conv3", builder)?;
        let cond_dim = conv3.c_out;
        let norm3 = pack_groupnorm_f32(
            st,
            "lllite_conditioning1.norm3",
            anima_group_count(cond_dim),
            1e-5,
            builder,
        )?;
        let mut resblocks = Vec::new();
        let mut ri = 0usize;
        while st.contains(&format!("lllite_conditioning1.resblocks.{ri}.conv1.weight")) {
            let rn1 = pack_groupnorm_f32(
                st,
                &format!("lllite_conditioning1.resblocks.{ri}.norm1"),
                anima_group_count(cond_dim),
                1e-5,
                builder,
            )?;
            let rc1 = pack_conv2d_nhwc_bf16(
                st,
                &format!("lllite_conditioning1.resblocks.{ri}.conv1"),
                builder,
            )?;
            let rn2 = pack_groupnorm_f32(
                st,
                &format!("lllite_conditioning1.resblocks.{ri}.norm2"),
                anima_group_count(cond_dim),
                1e-5,
                builder,
            )?;
            let rc2 = pack_conv2d_nhwc_bf16(
                st,
                &format!("lllite_conditioning1.resblocks.{ri}.conv2"),
                builder,
            )?;
            resblocks.push(AnimaLlliteResBlockSpec {
                norm1: rn1,
                conv1: rc1,
                norm2: rn2,
                conv2: rc2,
            });
            ri += 1;
        }
        let proj = pack_conv2d_nhwc_bf16(st, "lllite_conditioning1.proj", builder)?;
        let cond_emb_dim = proj.c_out;
        let out_norm =
            pack_layernorm_bf16(st, "lllite_conditioning1.out_norm", 1e-5, builder)?;

        let mut mod_prefixes: Vec<String> = st
            .tensor_names()
            .filter_map(|k| {
                if k.starts_with("lllite_dit_blocks_") && k.ends_with(".down.weight") {
                    k.strip_suffix(".down.weight").map(str::to_string)
                } else {
                    None
                }
            })
            .collect();
        mod_prefixes.sort();
        mod_prefixes.dedup();
        if mod_prefixes.is_empty() {
            bail!("Anima ControlLLLite has no `lllite_dit_blocks_*` modules");
        }

        let mut modules = HashMap::with_capacity(mod_prefixes.len());
        let mut model_dim = 0usize;
        let mut block_count = 0usize;
        for name in mod_prefixes {
            let rest = name
                .strip_prefix("lllite_dit_blocks_")
                .context("Invalid Anima LLLite key")?;
            let (blk_s, target_s) = rest
                .split_once('_')
                .context("Invalid Anima LLLite block_target")?;
            let blk_idx: usize = blk_s.parse()?;
            block_count = block_count.max(blk_idx + 1);
            let down = pack_dense_mat(st, &format!("{name}.down"), builder)?;
            let mid = pack_dense_mat(st, &format!("{name}.mid"), builder)?;
            let cond_to_film = pack_dense_mat(st, &format!("{name}.cond_to_film"), builder)?;
            let up = pack_dense_mat(st, &format!("{name}.up"), builder)?;
            let key = format!("{name}.depth_embed");
            let depth_embed_bf16_off = builder.push_made(st.bf16_byte_len(&key)?, || {
                st.read_bf16_bytes(&key)
            })?;
            model_dim = down.in_features;
            modules.insert(
                (blk_idx, target_s.to_string()),
                AnimaLlliteModuleSpec {
                    in_dim: down.in_features,
                    cond_emb_dim,
                    mlp_dim: down.out_features,
                    depth_embed_bf16_off,
                    down,
                    mid,
                    cond_to_film,
                    up,
                },
            );
        }

        Ok(PackedAnimaControl {
            cond_in_channels,
            cond_dim,
            cond_emb_dim,
            model_dim,
            block_count,
            conv1,
            norm1,
            conv2,
            norm2,
            conv3,
            norm3,
            resblocks,
            proj,
            out_norm,
            modules,
        })
    }

    pub fn cond_in_channels(&self) -> usize {
        self.spec.cond_in_channels
    }

    pub fn cond_emb_dim(&self) -> usize {
        self.spec.cond_emb_dim
    }

    pub fn model_dim(&self) -> usize {
        self.spec.model_dim
    }

    pub fn block_count(&self) -> usize {
        self.spec.block_count
    }

    pub fn module_count(&self) -> usize {
        self.spec.modules.len()
    }

    pub fn module(&self, block_idx: usize, target: &str) -> Option<&AnimaLlliteModuleSpec> {
        self.spec.modules.get(&(block_idx, target.to_string()))
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .cond_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    /// Encodes `[-1, 1]` conditioning image `[b, cond_in_channels, h_pix, w_pix]` (`16x` token grid)
    /// into `[b, (h_pix / 16) * (w_pix / 16), cond_emb_dim]` `BF16` on GPU (`anima/lllite.py:84-94`).
    pub unsafe fn encode_conditioning_device(
        &mut self,
        img_nchw_dev: *const c_void,
        img_dtype: DType,
        b: usize,
        h_pix: usize,
        w_pix: usize,
    ) -> Result<*const c_void> {
        let h1 = h_pix / 4;
        let w1 = w_pix / 4;
        let h2 = h1 / 4;
        let w2 = w1 / 4;
        let align = |v: usize| (v + 255) & !255;
        let spec = &self.spec;
        let out_bytes = align(b * h2 * w2 * spec.cond_emb_dim * 2);
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.cond_cap < out_bytes {
            self.cond_vmm = None;
            self.cond_cap = 0;
            self.cond_vmm = Some(VmmAllocation::alloc(&self.backend, out_bytes.max(4096))?);
            self.cond_cap = out_bytes.max(4096);
        }
        let max_c = spec
            .cond_dim
            .max(spec.cond_emb_dim)
            .max(spec.cond_in_channels);
        let feat_b = align(b * h_pix * w_pix * spec.cond_in_channels * 2)
            .max(align(b * h1 * w1 * max_c * 2));
        let im2col_b = align((b * h1 * w1 * 16 * max_c * 2).min(IM2COL_TILE_CAP_BYTES + 4096));
        let sc_need = feat_b * 3 + im2col_b;
        if self.scratch_cap < sc_need {
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, sc_need.max(4096))?);
            self.scratch_cap = sc_need.max(4096);
        }

        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let buf0 = s_base as *mut c_void;
        let buf1 = s_base.add(feat_b) as *mut c_void;
        let buf2 = s_base.add(feat_b * 2) as *mut c_void;
        let im2col = s_base.add(feat_b * 3) as *mut c_void;
        let w_base = weights[0] as *const u8;
        let stream = self.backend.compute_stream();

        let in_code = match img_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_nchw_to_nhwc_bf16(
            img_nchw_dev,
            buf0,
            b as i32,
            spec.cond_in_channels as i32,
            (h_pix * w_pix) as i32,
            in_code,
            stream,
        );
        exec_conv2d_nhwc_bf16(
            &self.backend,
            &spec.conv1,
            w_base,
            buf0,
            im2col,
            buf1,
            std::ptr::null(),
            0.0,
            b,
            h_pix,
            w_pix,
            h1,
            w1,
            4,
            4,
            0,
            0,
        )?;
        exec_groupnorm_nhwc_bf16(
            &self.backend,
            &spec.norm1,
            w_base,
            buf1,
            buf0,
            b,
            h1 * w1,
            true,
        );
        exec_conv2d_nhwc_bf16(
            &self.backend,
            &spec.conv2,
            w_base,
            buf0,
            im2col,
            buf1,
            std::ptr::null(),
            0.0,
            b,
            h1,
            w1,
            h1,
            w1,
            1,
            1,
            1,
            1,
        )?;
        exec_groupnorm_nhwc_bf16(
            &self.backend,
            &spec.norm2,
            w_base,
            buf1,
            buf0,
            b,
            h1 * w1,
            true,
        );
        exec_conv2d_nhwc_bf16(
            &self.backend,
            &spec.conv3,
            w_base,
            buf0,
            im2col,
            buf1,
            std::ptr::null(),
            0.0,
            b,
            h1,
            w1,
            h2,
            w2,
            4,
            4,
            0,
            0,
        )?;
        exec_groupnorm_nhwc_bf16(
            &self.backend,
            &spec.norm3,
            w_base,
            buf1,
            buf0,
            b,
            h2 * w2,
            true,
        );
        let mut cur = buf0;
        let mut alt = buf1;
        for rb in &spec.resblocks {
            exec_groupnorm_nhwc_bf16(
                &self.backend,
                &rb.norm1,
                w_base,
                cur,
                buf2,
                b,
                h2 * w2,
                true,
            );
            exec_conv2d_nhwc_bf16(
                &self.backend,
                &rb.conv1,
                w_base,
                buf2,
                im2col,
                alt,
                std::ptr::null(),
                0.0,
                b,
                h2,
                w2,
                h2,
                w2,
                1,
                1,
                1,
                1,
            )?;
            exec_groupnorm_nhwc_bf16(
                &self.backend,
                &rb.norm2,
                w_base,
                alt,
                buf2,
                b,
                h2 * w2,
                true,
            );
            exec_conv2d_nhwc_bf16(
                &self.backend,
                &rb.conv2,
                w_base,
                buf2,
                im2col,
                alt,
                cur,
                1.0,
                b,
                h2,
                w2,
                h2,
                w2,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut alt);
        }
        exec_conv2d_nhwc_bf16(
            &self.backend,
            &spec.proj,
            w_base,
            cur,
            std::ptr::null_mut(),
            alt,
            std::ptr::null(),
            0.0,
            b,
            h2,
            w2,
            h2,
            w2,
            1,
            1,
            0,
            0,
        )?;
        let out_ptr = self.cond_vmm.as_ref().unwrap().as_ptr() as *mut c_void;
        exec_layernorm_bf16(
            &self.backend,
            &spec.out_norm,
            w_base,
            alt,
            out_ptr,
            b * h2 * w2,
        );
        Ok(out_ptr as *const c_void)
    }
}

impl ParkableStage for ControlLLLiteAnimaEngine {
    fn stage_name(&self) -> &str {
        "controllllite_anima"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.cond_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.cond_cap = 0;
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}
