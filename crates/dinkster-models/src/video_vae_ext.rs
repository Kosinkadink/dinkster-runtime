//! Causal 3D Video VAEs for `HunyuanVideo 1.0` (`16ch`, `4x8x8`), `HunyuanVideo 1.5` Refiner
//! (`32ch`, `4x16x16`), and `SeedVR2` (`16ch`, `4x8x8`), all integrated with `ParkableStage`,
//! `ExactFootprint`, and `tiled_nd` 3D overlap-feathered tiling.

use crate::autoencoder_kl::{
    pack_groupnorm_f32, Conv2dNhwcSpec, GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_bias_add_residual_bf16, dk_groupnorm_silu_nhwc_bf16, dk_softmax_rows_bf16,
    dk_transpose_to_bf16,
};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::{BlobBuilder, BlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use rayon::prelude::*;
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

#[derive(Debug, Clone)]
struct Conv3dSpec {
    c_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    w_bf16_off: usize, // [c_out, kt * kh * kw * c_in]
    b_f32_off: Option<usize>,
}

fn has_conv3d_pfx(st: &SafetensorsFile, prefix: &str) -> bool {
    st.contains(&format!("{prefix}.weight")) || st.contains(&format!("{prefix}.conv.weight"))
}

fn pack_conv3d_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv3dSpec> {
    let eff = if st.contains(&format!("{prefix}.weight")) {
        prefix.to_string()
    } else if st.contains(&format!("{prefix}.conv.weight")) {
        format!("{prefix}.conv")
    } else {
        prefix.to_string()
    };
    let w_key = format!("{eff}.weight");
    let meta = st.meta(&w_key)?;
    let (c_out, c_in, kt, kh, kw) = match meta.shape.as_slice() {
        &[co, ci, d, h, w] => (co, ci, d, h, w),
        &[co, ci, h, w] => (co, ci, 1usize, h, w),
        &[co, ci] => (co, ci, 1usize, 1usize, 1usize),
        other => bail!("Unexpected Conv3d weight shape at {w_key}: {:?}", other),
    };
    let k_vol = kt * kh * kw;
    let k_col = k_vol * c_in;
    let raw = st.read_bf16_bytes(&w_key)?;
    let (w_bf16_off, dst_bytes) = builder.alloc_aligned_slice(c_out * k_col * 2);
    let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
    dst_u16
        .par_chunks_mut(k_col)
        .enumerate()
        .for_each(|(co, row)| {
            let src_co = &raw[co * k_col * 2..(co + 1) * k_col * 2];
            for ci in 0..c_in {
                let src_ci = &src_co[ci * k_vol * 2..(ci + 1) * k_vol * 2];
                for kv in 0..k_vol {
                    row[kv * c_in + ci] = u16::from_le_bytes([src_ci[kv * 2], src_ci[kv * 2 + 1]]);
                }
            }
        });
    let b_key = format!("{eff}.bias");
    let b_f32_off = if st.contains(&b_key) {
        Some(builder.push_pod(&st.read_f32_vec(&b_key)?))
    } else {
        None
    };
    Ok(Conv3dSpec {
        c_in,
        c_out,
        kt,
        kh,
        kw,
        w_bf16_off,
        b_f32_off,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PadMode3d {
    /// HunyuanVideo `CarriedConv3d`: causal replicate pad `(front = kt - 1, back = 0, top/left/bottom/right = replicate)`.
    CausalReplicateAll,
    /// HunyuanVideo 1.0 `Downsample`: causal front=2 replicate, asymmetric right=1, bottom=1 replicate, stride=(st, 2, 2).
    CausalReplicateAsymDown { st: usize },
    /// SeedVR2 `InflatedCausalConv3d`: repeat first frame `kt - 1` times on front, zero spatial pad `(kh/2, kw/2)`.
    CausalRepeatFirstZeroSpatial,
    /// SeedVR2 `Downsample`: repeat first frame `kt - 1` times on front, asymmetric zero spatial pad `(left=0, right=1, top=0, bottom=1)`, stride=(st, 2, 2).
    CausalRepeatFirstZeroAsymDown { st: usize },
}

#[allow(clippy::too_many_arguments)]
fn exec_conv3d_ndhwc_gpu(
    backend: &CudaBackend,
    spec: &Conv3dSpec,
    w_base: *const u8,
    x_ndhwc: &[u16], // [B, T, H, W, C_in]
    b: usize,
    t_in: usize,
    h_in: usize,
    w_in: usize,
    pad_mode: PadMode3d,
    im2col_vmm: &VmmAllocation,
    out_vmm: &VmmAllocation,
) -> Result<(Vec<u16>, usize, usize, usize)> {
    let stream = backend.compute_stream();
    let k_col = spec.kt * spec.kh * spec.kw * spec.c_in;

    if spec.kt == 1
        && spec.kh == 1
        && spec.kw == 1
        && matches!(
            pad_mode,
            PadMode3d::CausalReplicateAll | PadMode3d::CausalRepeatFirstZeroSpatial
        )
    {
        let m = b * t_in * h_in * w_in;
        let max_rows = (im2col_vmm.len_bytes() / (spec.c_in * 2).max(1))
            .min(m)
            .max(1);
        let mut row_off = 0usize;
        while row_off < m {
            let take = (m - row_off).min(max_rows);
            im2col_vmm.copy_from_host_async(
                0,
                bytemuck::cast_slice::<_, u8>(
                    &x_ndhwc[row_off * spec.c_in..(row_off + take) * spec.c_in],
                ),
                stream,
            )?;
            unsafe {
                let out_tile = out_vmm.ptr_offset(row_off * spec.c_out * 2);
                backend.gemm_float_raw(
                    im2col_vmm.as_ptr(),
                    w_base.add(spec.w_bf16_off) as *const c_void,
                    std::ptr::null(),
                    out_tile,
                    take,
                    spec.c_out,
                    spec.c_in,
                    DType::BF16,
                    1.0,
                    0.0,
                )?;
                if let Some(bo) = spec.b_f32_off {
                    dk_bias_add_residual_bf16(
                        out_tile,
                        w_base.add(bo) as *const f32,
                        std::ptr::null(),
                        take as i64,
                        spec.c_out as i32,
                        0.0,
                        stream,
                    );
                }
            }
            backend.sync_compute()?;
            row_off += take;
        }
        let mut out = vec![0u16; m * spec.c_out];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut out), stream)?;
        backend.sync_compute()?;
        return Ok((out, t_in, h_in, w_in));
    }

    let front_t = (spec.kt - 1) as isize;
    let (st, sh, sw, pad_top, pad_left, t_out, h_out, w_out, replicate_spatial) = match pad_mode {
        PadMode3d::CausalReplicateAll => (
            1usize,
            1usize,
            1usize,
            (spec.kh / 2) as isize,
            (spec.kw / 2) as isize,
            t_in,
            h_in,
            w_in,
            true,
        ),
        PadMode3d::CausalRepeatFirstZeroSpatial => (
            1,
            1,
            1,
            (spec.kh / 2) as isize,
            (spec.kw / 2) as isize,
            t_in,
            h_in,
            w_in,
            false,
        ),
        PadMode3d::CausalReplicateAsymDown { st } => (
            st,
            2,
            2,
            0,
            0,
            (t_in + (front_t as usize) - spec.kt) / st + 1,
            h_in / 2,
            w_in / 2,
            true,
        ),
        PadMode3d::CausalRepeatFirstZeroAsymDown { st } => (
            st,
            2,
            2,
            0,
            0,
            (t_in + (front_t as usize) - spec.kt) / st + 1,
            h_in / 2,
            w_in / 2,
            false,
        ),
    };

    let m = b * t_out * h_out * w_out;
    let max_tile_rows = ((im2col_vmm.len_bytes() / (k_col * 2).max(1)).max(64) & !63)
        .min(m)
        .max(1);
    let mut col_host = vec![0u16; max_tile_rows * k_col];
    let hw_out = h_out * w_out;
    let thw_out = t_out * hw_out;

    let mut row_off = 0usize;
    while row_off < m {
        let take = (m - row_off).min(max_tile_rows);
        col_host[..take * k_col]
            .par_chunks_mut(k_col)
            .enumerate()
            .for_each(|(ri, dst_row)| {
                let g = row_off + ri;
                let bi = g / thw_out;
                let rem_t = g % thw_out;
                let oti = rem_t / hw_out;
                let rem_hw = rem_t % hw_out;
                let oyi = rem_hw / w_out;
                let oxi = rem_hw % w_out;

                let base_t = (oti * st) as isize - front_t;
                let base_y = (oyi * sh) as isize - pad_top;
                let base_x = (oxi * sw) as isize - pad_left;

                for dt in 0..spec.kt {
                    let st_idx = (base_t + (dt as isize)).clamp(0, (t_in as isize) - 1) as usize;
                    for dy in 0..spec.kh {
                        let raw_y = base_y + (dy as isize);
                        for dx in 0..spec.kw {
                            let raw_x = base_x + (dx as isize);
                            let kv = (dt * spec.kh + dy) * spec.kw + dx;
                            let dst = &mut dst_row[kv * spec.c_in..(kv + 1) * spec.c_in];
                            if replicate_spatial {
                                let sy = raw_y.clamp(0, (h_in as isize) - 1) as usize;
                                let sx = raw_x.clamp(0, (w_in as isize) - 1) as usize;
                                let src_off =
                                    (((bi * t_in + st_idx) * h_in + sy) * w_in + sx) * spec.c_in;
                                dst.copy_from_slice(&x_ndhwc[src_off..src_off + spec.c_in]);
                            } else if raw_y >= 0
                                && (raw_y as usize) < h_in
                                && raw_x >= 0
                                && (raw_x as usize) < w_in
                            {
                                let src_off = (((bi * t_in + st_idx) * h_in + (raw_y as usize))
                                    * w_in
                                    + (raw_x as usize))
                                    * spec.c_in;
                                dst.copy_from_slice(&x_ndhwc[src_off..src_off + spec.c_in]);
                            } else {
                                dst.fill(0);
                            }
                        }
                    }
                }
            });

        im2col_vmm.copy_from_host_async(
            0,
            bytemuck::cast_slice::<_, u8>(&col_host[..take * k_col]),
            stream,
        )?;
        unsafe {
            let out_tile = out_vmm.ptr_offset(row_off * spec.c_out * 2);
            backend.gemm_float_raw(
                im2col_vmm.as_ptr(),
                w_base.add(spec.w_bf16_off) as *const c_void,
                std::ptr::null(),
                out_tile,
                take,
                spec.c_out,
                k_col,
                DType::BF16,
                1.0,
                0.0,
            )?;
            if let Some(bo) = spec.b_f32_off {
                dk_bias_add_residual_bf16(
                    out_tile,
                    w_base.add(bo) as *const f32,
                    std::ptr::null(),
                    take as i64,
                    spec.c_out as i32,
                    0.0,
                    stream,
                );
            }
        }
        backend.sync_compute()?;
        row_off += take;
    }

    let mut out = vec![0u16; m * spec.c_out];
    out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut out), stream)?;
    backend.sync_compute()?;
    Ok((out, t_out, h_out, w_out))
}

fn run_groupnorm_3d_gpu(
    backend: &CudaBackend,
    gn: &GroupNormSpec,
    w_base: *const u8,
    x_ndhwc: &[u16],
    b: usize,
    thw: usize,
    apply_silu: bool,
    in_vmm: &VmmAllocation,
    out_vmm: &VmmAllocation,
) -> Result<Vec<u16>> {
    let stream = backend.compute_stream();
    in_vmm.copy_from_host_async(0, bytemuck::cast_slice::<_, u8>(x_ndhwc), stream)?;
    unsafe {
        dk_groupnorm_silu_nhwc_bf16(
            in_vmm.as_ptr(),
            w_base.add(gn.w_f32_off) as *const f32,
            w_base.add(gn.b_f32_off) as *const f32,
            out_vmm.ptr_offset(0),
            b as i32,
            thw as i32,
            gn.channels as i32,
            gn.num_groups as i32,
            gn.eps,
            i32::from(apply_silu),
            stream,
        );
    }
    let mut dst = vec![0u16; x_ndhwc.len()];
    out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut dst), stream)?;
    backend.sync_compute()?;
    Ok(dst)
}

/// HunyuanVideo 1.5 `RMS_norm`: `F.normalize(x, p=2, dim=C, eps=1e-12) * sqrt(C) * gamma` (+ optional `SiLU`).
fn run_hy15_rms_norm_ndhwc(x_ndhwc: &[u16], gamma: &[f32], apply_silu: bool) -> Vec<u16> {
    let c = gamma.len();
    let sqrt_c = (c as f32).sqrt();
    let mut out = vec![0u16; x_ndhwc.len()];
    out.par_chunks_mut(c)
        .zip(x_ndhwc.par_chunks(c))
        .for_each(|(dst, src)| {
            let mut sq = 0.0f32;
            for &bits in src {
                let v = bf16::from_bits(bits).to_f32();
                sq += v * v;
            }
            let scale = sqrt_c / sq.sqrt().max(1e-12);
            for d in 0..c {
                let mut y = bf16::from_bits(src[d]).to_f32() * scale * gamma[d];
                if apply_silu {
                    y = y / (1.0f32 + (-y).exp());
                }
                dst[d] = bf16::from_f32(y).to_bits();
            }
        });
    out
}

/// GPU Tensor-Core single-head attention over `[batch_groups, seq_len, dim]` (`dim in {512, 1024}`).
#[allow(clippy::too_many_arguments)]
fn exec_single_head_attn_ndhwc_gpu(
    backend: &Arc<CudaBackend>,
    q_spec: &Conv3dSpec,
    k_spec: &Conv3dSpec,
    v_spec: &Conv3dSpec,
    proj_spec: &Conv3dSpec,
    w_base: *const u8,
    normed_ndhwc: &[u16],
    x_resid_ndhwc: &[u16],
    batch_groups: usize,
    seq_len: usize,
    im2col_vmm: &VmmAllocation,
    out_vmm: &VmmAllocation,
) -> Result<Vec<u16>> {
    let c = q_spec.c_out;
    let (q, _, _, _) = exec_conv3d_ndhwc_gpu(
        backend,
        q_spec,
        w_base,
        normed_ndhwc,
        batch_groups,
        seq_len,
        1,
        1,
        PadMode3d::CausalReplicateAll,
        im2col_vmm,
        out_vmm,
    )?;
    let (k, _, _, _) = exec_conv3d_ndhwc_gpu(
        backend,
        k_spec,
        w_base,
        normed_ndhwc,
        batch_groups,
        seq_len,
        1,
        1,
        PadMode3d::CausalReplicateAll,
        im2col_vmm,
        out_vmm,
    )?;
    let (v, _, _, _) = exec_conv3d_ndhwc_gpu(
        backend,
        v_spec,
        w_base,
        normed_ndhwc,
        batch_groups,
        seq_len,
        1,
        1,
        PadMode3d::CausalReplicateAll,
        im2col_vmm,
        out_vmm,
    )?;

    let stream = backend.compute_stream();
    let scale = (c as f32).powf(-0.5);
    let q_tile_max = 1024usize;
    let elem_bytes = seq_len * c * 2;
    let scores_bytes = q_tile_max.min(seq_len).max(1) * seq_len * 2;
    let attn_ws =
        VmmAllocation::alloc(backend, (elem_bytes * 5 + scores_bytes + 4096).max(4 << 20))?;

    let mut attn_cat = vec![0u16; batch_groups * seq_len * c];
    unsafe {
        let q_ptr = attn_ws.ptr_offset(0);
        let k_ptr = attn_ws.ptr_offset(elem_bytes);
        let v_ptr = attn_ws.ptr_offset(elem_bytes * 2);
        let vt_ptr = attn_ws.ptr_offset(elem_bytes * 3);
        let out_ptr = attn_ws.ptr_offset(elem_bytes * 4);
        let sc_ptr = attn_ws.ptr_offset(elem_bytes * 5);

        for bg in 0..batch_groups {
            let sl = bg * seq_len * c;
            backend.h2d_copy_sync(
                q_ptr,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&q[sl..sl + seq_len * c]).as_ptr()
                        as *const c_void) as *const u8,
                    elem_bytes,
                ),
            )?;
            backend.h2d_copy_sync(
                k_ptr,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&k[sl..sl + seq_len * c]).as_ptr()
                        as *const c_void) as *const u8,
                    elem_bytes,
                ),
            )?;
            backend.h2d_copy_sync(
                v_ptr,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&v[sl..sl + seq_len * c]).as_ptr()
                        as *const c_void) as *const u8,
                    elem_bytes,
                ),
            )?;
            dk_transpose_to_bf16(
                v_ptr,
                vt_ptr,
                seq_len as i64,
                c as i64,
                DType::BF16.gemm_code(),
                stream,
            );
            let mut q0 = 0usize;
            while q0 < seq_len {
                let bq = (seq_len - q0).min(q_tile_max);
                backend.gemm_float_raw(
                    (q_ptr as *const u8).add(q0 * c * 2) as *const c_void,
                    k_ptr,
                    std::ptr::null(),
                    sc_ptr,
                    bq,
                    seq_len,
                    c,
                    DType::BF16,
                    scale,
                    0.0,
                )?;
                dk_softmax_rows_bf16(sc_ptr, bq as i32, seq_len as i32, stream);
                backend.gemm_float_raw(
                    sc_ptr,
                    vt_ptr,
                    std::ptr::null(),
                    (out_ptr as *mut u8).add(q0 * c * 2) as *mut c_void,
                    bq,
                    c,
                    seq_len,
                    DType::BF16,
                    1.0,
                    0.0,
                )?;
                q0 += bq;
            }
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut attn_cat[sl..sl + seq_len * c])
                        .as_mut_ptr() as *mut c_void) as *mut u8,
                    elem_bytes,
                ),
                out_ptr,
            )?;
            backend.sync_compute()?;
        }
    }

    let (mut proj, _, _, _) = exec_conv3d_ndhwc_gpu(
        backend,
        proj_spec,
        w_base,
        &attn_cat,
        batch_groups,
        seq_len,
        1,
        1,
        PadMode3d::CausalReplicateAll,
        im2col_vmm,
        out_vmm,
    )?;
    proj.par_iter_mut()
        .zip(x_resid_ndhwc.par_iter())
        .for_each(|(p, &r)| {
            *p = bf16::from_f32(bf16::from_bits(*p).to_f32() + bf16::from_bits(r).to_f32())
                .to_bits();
        });
    Ok(proj)
}

fn ndhwc_bf16_to_bcthw_f32(
    src: &[u16],
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; b * c * t * h * w];
    for bi in 0..b {
        for ti in 0..t {
            for yi in 0..h {
                for xi in 0..w {
                    let sb = (((bi * t + ti) * h + yi) * w + xi) * c;
                    for ci in 0..c {
                        dst[(((bi * c + ci) * t + ti) * h + yi) * w + xi] =
                            bf16::from_bits(src[sb + ci]).to_f32();
                    }
                }
            }
        }
    }
    dst
}

fn bcthw_f32_to_ndhwc_bf16(
    src: &[f32],
    b: usize,
    c: usize,
    t: usize,
    h: usize,
    w: usize,
    scale_mul: f32,
) -> Vec<u16> {
    let mut dst = vec![0u16; b * t * h * w * c];
    for bi in 0..b {
        for ti in 0..t {
            for yi in 0..h {
                for xi in 0..w {
                    let db = (((bi * t + ti) * h + yi) * w + xi) * c;
                    for ci in 0..c {
                        let v = src[(((bi * c + ci) * t + ti) * h + yi) * w + xi] * scale_mul;
                        dst[db + ci] = bf16::from_f32(v).to_bits();
                    }
                }
            }
        }
    }
    dst
}

// ============================================================================
// 1. `HunyuanVideoVaeEngine` (`1.0` 16ch 4x8x8 & `1.5` Refiner 32ch 4x16x16)
// ============================================================================

#[derive(Debug, Clone)]
enum HyNormSpec {
    GroupNorm(GroupNormSpec),
    RmsGamma(Vec<f32>),
}

#[derive(Debug, Clone)]
struct HyResBlock3d {
    norm1: HyNormSpec,
    conv1: Conv3dSpec,
    norm2: HyNormSpec,
    conv2: Conv3dSpec,
    shortcut: Option<Conv3dSpec>,
}

#[derive(Debug, Clone)]
struct HyMidAttn3d {
    norm: HyNormSpec,
    q: Conv3dSpec,
    k: Conv3dSpec,
    v: Conv3dSpec,
    proj_out: Conv3dSpec,
}

#[derive(Debug, Clone)]
enum HyUpOp {
    /// HunyuanVideo 1.0 nearest `(st, 2, 2)` (frame 0 `(1,2,2)`, rest `(st,2,2)`) + `CarriedConv3d`.
    NearestConv { st: usize, conv: Conv3dSpec },
    /// HunyuanVideo 1.5 `UpSmpl` (`CarriedConv3d` -> channel-to-space + `repeat_interleave` shortcut).
    Hy15ChannelToSpace {
        in_c: usize,
        out_c: usize,
        tus: bool,
        conv: Conv3dSpec,
    },
}

#[derive(Debug, Clone)]
enum HyDownOp {
    /// HunyuanVideo 1.0 strided `CarriedConv3d` (`stride = (st, 2, 2)`).
    StridedConv { st: usize, conv: Conv3dSpec },
    /// HunyuanVideo 1.5 `DnSmpl` (`CarriedConv3d` -> space-to-channel + grouped-mean shortcut).
    Hy15SpaceToChannel {
        in_c: usize,
        out_c: usize,
        tds: bool,
        conv: Conv3dSpec,
    },
}

#[derive(Debug, Clone)]
struct HyDecoderSpec {
    is_hy15: bool,
    z_channels: usize,
    scale_factor: f32,
    spatial_ratio: usize,
    post_quant_conv: Option<Conv3dSpec>,
    conv_in: Conv3dSpec,
    mid1: HyResBlock3d,
    mid_attn: HyMidAttn3d,
    mid2: HyResBlock3d,
    up_stages: Vec<(Vec<HyResBlock3d>, Option<HyUpOp>)>,
    norm_out: HyNormSpec,
    conv_out: Conv3dSpec,
}

#[derive(Debug, Clone)]
struct HyEncoderSpec {
    is_hy15: bool,
    z_channels: usize,
    double_z_channels: usize,
    scale_factor: f32,
    conv_in: Conv3dSpec,
    down_stages: Vec<(Vec<HyResBlock3d>, Option<HyDownOp>)>,
    mid1: HyResBlock3d,
    mid_attn: HyMidAttn3d,
    mid2: HyResBlock3d,
    norm_out: HyNormSpec,
    conv_out: Conv3dSpec,
    quant_conv: Option<Conv3dSpec>,
}

fn pack_hy_norm(
    st: &SafetensorsFile,
    prefix: &str,
    is_hy15: bool,
    builder: &mut impl BlobSink,
) -> Result<HyNormSpec> {
    if is_hy15 {
        Ok(HyNormSpec::RmsGamma(
            st.read_f32_vec(&format!("{prefix}.gamma"))?,
        ))
    } else {
        Ok(HyNormSpec::GroupNorm(pack_groupnorm_f32(
            st, prefix, 32, 1e-6, builder,
        )?))
    }
}

fn pack_hy_resblock(
    st: &SafetensorsFile,
    prefix: &str,
    is_hy15: bool,
    builder: &mut impl BlobSink,
) -> Result<HyResBlock3d> {
    let norm1 = pack_hy_norm(st, &format!("{prefix}.norm1"), is_hy15, builder)?;
    let conv1 = pack_conv3d_bf16(st, &format!("{prefix}.conv1"), builder)?;
    let norm2 = pack_hy_norm(st, &format!("{prefix}.norm2"), is_hy15, builder)?;
    let conv2 = pack_conv3d_bf16(st, &format!("{prefix}.conv2"), builder)?;
    let shortcut = if has_conv3d_pfx(st, &format!("{prefix}.nin_shortcut")) {
        Some(pack_conv3d_bf16(
            st,
            &format!("{prefix}.nin_shortcut"),
            builder,
        )?)
    } else {
        None
    };
    Ok(HyResBlock3d {
        norm1,
        conv1,
        norm2,
        conv2,
        shortcut,
    })
}

pub struct HunyuanVideoVaeEngine {
    backend: Arc<CudaBackend>,
    decoder: HyDecoderSpec,
    encoder: Option<HyEncoderSpec>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
}

impl HunyuanVideoVaeEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)
            .with_context(|| format!("Failed to open HunyuanVideo VAE {:?}", path))?;
        let pfx = if has_conv3d_pfx(&st, "decoder.conv_in") {
            ""
        } else if has_conv3d_pfx(&st, "vae.decoder.conv_in") {
            "vae."
        } else {
            bail!("Missing decoder.conv_in.weight in {}", path.display())
        };

        let is_hy15 = st.contains(&format!("{pfx}decoder.norm_out.gamma"));
        let mut builder = BlobBuilder::with_capacity(256 << 20);

        let post_quant_conv = if has_conv3d_pfx(&st, &format!("{pfx}post_quant_conv")) {
            Some(pack_conv3d_bf16(
                &st,
                &format!("{pfx}post_quant_conv"),
                &mut builder,
            )?)
        } else {
            None
        };
        let dec_conv_in = pack_conv3d_bf16(&st, &format!("{pfx}decoder.conv_in"), &mut builder)?;
        let z_channels = dec_conv_in.c_in;
        let scale_factor = if is_hy15 { 1.03682f32 } else { 0.476986f32 };

        let dec_mid1 = pack_hy_resblock(
            &st,
            &format!("{pfx}decoder.mid.block_1"),
            is_hy15,
            &mut builder,
        )?;
        let dec_mid_attn = HyMidAttn3d {
            norm: pack_hy_norm(
                &st,
                &format!("{pfx}decoder.mid.attn_1.norm"),
                is_hy15,
                &mut builder,
            )?,
            q: pack_conv3d_bf16(&st, &format!("{pfx}decoder.mid.attn_1.q"), &mut builder)?,
            k: pack_conv3d_bf16(&st, &format!("{pfx}decoder.mid.attn_1.k"), &mut builder)?,
            v: pack_conv3d_bf16(&st, &format!("{pfx}decoder.mid.attn_1.v"), &mut builder)?,
            proj_out: pack_conv3d_bf16(
                &st,
                &format!("{pfx}decoder.mid.attn_1.proj_out"),
                &mut builder,
            )?,
        };
        let dec_mid2 = pack_hy_resblock(
            &st,
            &format!("{pfx}decoder.mid.block_2"),
            is_hy15,
            &mut builder,
        )?;

        let mut num_up = 0usize;
        while has_conv3d_pfx(&st, &format!("{pfx}decoder.up.{num_up}.block.0.conv1")) {
            num_up += 1;
        }
        let mut up_stages = Vec::with_capacity(num_up);
        if is_hy15 {
            // HY1.5 `decoder.up.0..4` is ALREADY in forward execution order (`up.{0,1}` `tus=true`, `up.{2,3}` `tus=false`)!
            for lvl in 0..num_up {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while has_conv3d_pfx(&st, &format!("{pfx}decoder.up.{lvl}.block.{bi}.conv1")) {
                    blks.push(pack_hy_resblock(
                        &st,
                        &format!("{pfx}decoder.up.{lvl}.block.{bi}"),
                        true,
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let up_op = if has_conv3d_pfx(&st, &format!("{pfx}decoder.up.{lvl}.upsample.conv"))
                {
                    let conv = pack_conv3d_bf16(
                        &st,
                        &format!("{pfx}decoder.up.{lvl}.upsample.conv"),
                        &mut builder,
                    )?;
                    let tus = lvl < 2;
                    let fct = if tus { 8 } else { 4 };
                    let in_c = conv.c_in;
                    let out_c = conv.c_out / fct;
                    Some(HyUpOp::Hy15ChannelToSpace {
                        in_c,
                        out_c,
                        tus,
                        conv,
                    })
                } else {
                    None
                };
                up_stages.push((blks, up_op));
            }
        } else {
            // HY1.0 `decoder.up.{3..0}` runs in reverse (`up.3` `(1,2,2)`, `up.2` `(2,2,2)`, `up.1` `(2,2,2)`, `up.0` none)!
            for lvl in (0..num_up).rev() {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while has_conv3d_pfx(&st, &format!("{pfx}decoder.up.{lvl}.block.{bi}.conv1")) {
                    blks.push(pack_hy_resblock(
                        &st,
                        &format!("{pfx}decoder.up.{lvl}.block.{bi}"),
                        false,
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let up_op = if has_conv3d_pfx(&st, &format!("{pfx}decoder.up.{lvl}.upsample.conv"))
                {
                    let conv = pack_conv3d_bf16(
                        &st,
                        &format!("{pfx}decoder.up.{lvl}.upsample.conv"),
                        &mut builder,
                    )?;
                    let st_up = if lvl == num_up - 1 { 1usize } else { 2usize };
                    Some(HyUpOp::NearestConv { st: st_up, conv })
                } else {
                    None
                };
                up_stages.push((blks, up_op));
            }
        }
        let spatial_ratio = 1usize << up_stages.iter().filter(|(_, op)| op.is_some()).count();
        let dec_norm_out = pack_hy_norm(
            &st,
            &format!("{pfx}decoder.norm_out"),
            is_hy15,
            &mut builder,
        )?;
        let dec_conv_out = pack_conv3d_bf16(&st, &format!("{pfx}decoder.conv_out"), &mut builder)?;

        let encoder = if has_conv3d_pfx(&st, &format!("{pfx}encoder.conv_in")) {
            let enc_conv_in =
                pack_conv3d_bf16(&st, &format!("{pfx}encoder.conv_in"), &mut builder)?;
            let mut down_stages = Vec::new();
            let mut lvl = 0usize;
            while has_conv3d_pfx(&st, &format!("{pfx}encoder.down.{lvl}.block.0.conv1")) {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while has_conv3d_pfx(&st, &format!("{pfx}encoder.down.{lvl}.block.{bi}.conv1")) {
                    blks.push(pack_hy_resblock(
                        &st,
                        &format!("{pfx}encoder.down.{lvl}.block.{bi}"),
                        is_hy15,
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let down_op =
                    if has_conv3d_pfx(&st, &format!("{pfx}encoder.down.{lvl}.downsample.conv")) {
                        let conv = pack_conv3d_bf16(
                            &st,
                            &format!("{pfx}encoder.down.{lvl}.downsample.conv"),
                            &mut builder,
                        )?;
                        if is_hy15 {
                            let tds = lvl >= 2;
                            let fct = if tds { 8 } else { 4 };
                            let in_c = conv.c_in;
                            let out_c = conv.c_out * fct;
                            Some(HyDownOp::Hy15SpaceToChannel {
                                in_c,
                                out_c,
                                tds,
                                conv,
                            })
                        } else {
                            let st_d = if lvl == 0 { 1usize } else { 2usize };
                            Some(HyDownOp::StridedConv { st: st_d, conv })
                        }
                    } else {
                        None
                    };
                down_stages.push((blks, down_op));
                lvl += 1;
            }
            let em1 = pack_hy_resblock(
                &st,
                &format!("{pfx}encoder.mid.block_1"),
                is_hy15,
                &mut builder,
            )?;
            let ema = HyMidAttn3d {
                norm: pack_hy_norm(
                    &st,
                    &format!("{pfx}encoder.mid.attn_1.norm"),
                    is_hy15,
                    &mut builder,
                )?,
                q: pack_conv3d_bf16(&st, &format!("{pfx}encoder.mid.attn_1.q"), &mut builder)?,
                k: pack_conv3d_bf16(&st, &format!("{pfx}encoder.mid.attn_1.k"), &mut builder)?,
                v: pack_conv3d_bf16(&st, &format!("{pfx}encoder.mid.attn_1.v"), &mut builder)?,
                proj_out: pack_conv3d_bf16(
                    &st,
                    &format!("{pfx}encoder.mid.attn_1.proj_out"),
                    &mut builder,
                )?,
            };
            let em2 = pack_hy_resblock(
                &st,
                &format!("{pfx}encoder.mid.block_2"),
                is_hy15,
                &mut builder,
            )?;
            let en_out = pack_hy_norm(
                &st,
                &format!("{pfx}encoder.norm_out"),
                is_hy15,
                &mut builder,
            )?;
            let ec_out = pack_conv3d_bf16(&st, &format!("{pfx}encoder.conv_out"), &mut builder)?;
            let qc = if has_conv3d_pfx(&st, &format!("{pfx}quant_conv")) {
                Some(pack_conv3d_bf16(
                    &st,
                    &format!("{pfx}quant_conv"),
                    &mut builder,
                )?)
            } else {
                None
            };
            Some(HyEncoderSpec {
                is_hy15,
                z_channels,
                double_z_channels: ec_out.c_out,
                scale_factor,
                conv_in: enc_conv_in,
                down_stages,
                mid1: em1,
                mid_attn: ema,
                mid2: em2,
                norm_out: en_out,
                conv_out: ec_out,
                quant_conv: qc,
            })
        } else {
            None
        };

        let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
        let weights_mirror = None;

        Ok(Self {
            backend: Arc::clone(backend),
            decoder: HyDecoderSpec {
                is_hy15,
                z_channels,
                scale_factor,
                spatial_ratio,
                post_quant_conv,
                conv_in: dec_conv_in,
                mid1: dec_mid1,
                mid_attn: dec_mid_attn,
                mid2: dec_mid2,
                up_stages,
                norm_out: dec_norm_out,
                conv_out: dec_conv_out,
            },
            encoder,
            weights_vmm,
            weights_mirror,
            parked: false,
        })
    }

    pub fn z_channels(&self) -> usize {
        self.decoder.z_channels
    }

    pub fn spatial_ratio(&self) -> usize {
        self.decoder.spatial_ratio
    }

    pub fn scale_factor(&self) -> f32 {
        self.decoder.scale_factor
    }

    fn apply_hy_norm(
        backend: &CudaBackend,
        norm: &HyNormSpec,
        w_base: *const u8,
        x: &[u16],
        b: usize,
        thw: usize,
        apply_silu: bool,
        in_vmm: &VmmAllocation,
        out_vmm: &VmmAllocation,
    ) -> Result<Vec<u16>> {
        match norm {
            HyNormSpec::GroupNorm(gn) => {
                run_groupnorm_3d_gpu(backend, gn, w_base, x, b, thw, apply_silu, in_vmm, out_vmm)
            }
            HyNormSpec::RmsGamma(gamma) => Ok(run_hy15_rms_norm_ndhwc(x, gamma, apply_silu)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_hy_resblock(
        backend: &CudaBackend,
        rb: &HyResBlock3d,
        w_base: *const u8,
        x: &[u16],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        im2col_vmm: &VmmAllocation,
        out_vmm: &VmmAllocation,
    ) -> Result<Vec<u16>> {
        let h1 = Self::apply_hy_norm(
            backend,
            &rb.norm1,
            w_base,
            x,
            b,
            t * h * w,
            true,
            im2col_vmm,
            out_vmm,
        )?;
        let (c1, _, _, _) = exec_conv3d_ndhwc_gpu(
            backend,
            &rb.conv1,
            w_base,
            &h1,
            b,
            t,
            h,
            w,
            PadMode3d::CausalReplicateAll,
            im2col_vmm,
            out_vmm,
        )?;
        let h2 = Self::apply_hy_norm(
            backend,
            &rb.norm2,
            w_base,
            &c1,
            b,
            t * h * w,
            true,
            im2col_vmm,
            out_vmm,
        )?;
        let (mut c2, _, _, _) = exec_conv3d_ndhwc_gpu(
            backend,
            &rb.conv2,
            w_base,
            &h2,
            b,
            t,
            h,
            w,
            PadMode3d::CausalReplicateAll,
            im2col_vmm,
            out_vmm,
        )?;
        let skip = if let Some(sc) = &rb.shortcut {
            exec_conv3d_ndhwc_gpu(
                backend,
                sc,
                w_base,
                x,
                b,
                t,
                h,
                w,
                PadMode3d::CausalReplicateAll,
                im2col_vmm,
                out_vmm,
            )?
            .0
        } else {
            x.to_vec()
        };
        c2.par_iter_mut().zip(skip.par_iter()).for_each(|(d, &s)| {
            *d = bf16::from_f32(bf16::from_bits(*d).to_f32() + bf16::from_bits(s).to_f32())
                .to_bits();
        });
        Ok(c2)
    }

    /// Decodes scaled `[B, z_ch, T_lat, H_lat, W_lat]` latents into `[B, 3, 4*(T_lat-1)+1, H_px, W_px]` RGB in `[-1, 1]`.
    pub fn decode_host_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let dec = self.decoder.clone();
        if z_bcthw.len() != b * dec.z_channels * t_lat * h_lat * w_lat {
            bail!("HunyuanVideoVaeEngine::decode_host_f32 input len mismatch");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur_t = t_lat;
        let mut cur_h = h_lat;
        let mut cur_w = w_lat;
        let mut cur = bcthw_f32_to_ndhwc_bf16(
            z_bcthw,
            b,
            dec.z_channels,
            t_lat,
            h_lat,
            w_lat,
            1.0f32 / dec.scale_factor,
        );

        let max_vox = b * (4 * t_lat) * (dec.spatial_ratio * h_lat) * (dec.spatial_ratio * w_lat);
        let max_buf_bytes = (max_vox * 256 * 2)
            .max(b * t_lat * h_lat * w_lat * 8192 * 2)
            .max(IM2COL_TILE_CAP_BYTES);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, max_buf_bytes)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_buf_bytes)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        if let Some(pqc) = &dec.post_quant_conv {
            cur = exec_conv3d_ndhwc_gpu(
                &self.backend,
                pqc,
                w_base,
                &cur,
                b,
                cur_t,
                cur_h,
                cur_w,
                PadMode3d::CausalReplicateAll,
                &im2col_vmm,
                &out_vmm,
            )?
            .0;
        }

        let z_unscaled_copy = if dec.is_hy15 { Some(cur.clone()) } else { None };
        cur = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &dec.conv_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalReplicateAll,
            &im2col_vmm,
            &out_vmm,
        )?
        .0;
        if let Some(z_rep) = z_unscaled_copy {
            // HY1.5 `h = decoder.conv_in(z) + z.repeat_interleave(32, dim=1)` (`32 -> 1024`)
            let rep = dec.conv_in.c_out / dec.z_channels;
            cur.par_chunks_mut(dec.conv_in.c_out)
                .zip(z_rep.par_chunks(dec.z_channels))
                .for_each(|(dst, zs)| {
                    for ci in 0..dec.z_channels {
                        let zv = bf16::from_bits(zs[ci]).to_f32();
                        for r in 0..rep {
                            let idx = ci * rep + r;
                            dst[idx] =
                                bf16::from_f32(bf16::from_bits(dst[idx]).to_f32() + zv).to_bits();
                        }
                    }
                });
        }

        cur = Self::exec_hy_resblock(
            &self.backend,
            &dec.mid1,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        let normed_mid = Self::apply_hy_norm(
            &self.backend,
            &dec.mid_attn.norm,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            false,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = exec_single_head_attn_ndhwc_gpu(
            &self.backend,
            &dec.mid_attn.q,
            &dec.mid_attn.k,
            &dec.mid_attn.v,
            &dec.mid_attn.proj_out,
            w_base,
            &normed_mid,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = Self::exec_hy_resblock(
            &self.backend,
            &dec.mid2,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;

        for (blks, up_opt) in &dec.up_stages {
            for rb in blks {
                cur = Self::exec_hy_resblock(
                    &self.backend,
                    rb,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    &im2col_vmm,
                    &out_vmm,
                )?;
            }
            if let Some(up) = up_opt {
                match up {
                    HyUpOp::NearestConv { st: st_up, conv } => {
                        let c = conv.c_in;
                        let next_t = if *st_up == 2 { 2 * cur_t - 1 } else { cur_t };
                        let next_h = cur_h * 2;
                        let next_w = cur_w * 2;
                        let mut up_buf = vec![0u16; b * next_t * next_h * next_w * c];
                        for bi in 0..b {
                            for ot in 0..next_t {
                                let it = if *st_up == 2 && ot > 0 {
                                    1 + (ot - 1) / 2
                                } else if *st_up == 2 {
                                    0
                                } else {
                                    ot
                                };
                                for oy in 0..next_h {
                                    for ox in 0..next_w {
                                        let s_off = (((bi * cur_t + it) * cur_h + (oy / 2))
                                            * cur_w
                                            + (ox / 2))
                                            * c;
                                        let d_off =
                                            (((bi * next_t + ot) * next_h + oy) * next_w + ox) * c;
                                        up_buf[d_off..d_off + c]
                                            .copy_from_slice(&cur[s_off..s_off + c]);
                                    }
                                }
                            }
                        }
                        cur_t = next_t;
                        cur_h = next_h;
                        cur_w = next_w;
                        cur = exec_conv3d_ndhwc_gpu(
                            &self.backend,
                            conv,
                            w_base,
                            &up_buf,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            PadMode3d::CausalReplicateAll,
                            &im2col_vmm,
                            &out_vmm,
                        )?
                        .0;
                    }
                    HyUpOp::Hy15ChannelToSpace {
                        in_c,
                        out_c,
                        tus,
                        conv,
                    } => {
                        let (conv_h, _, _, _) = exec_conv3d_ndhwc_gpu(
                            &self.backend,
                            conv,
                            w_base,
                            &cur,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            PadMode3d::CausalReplicateAll,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        let fct = if *tus { 8 } else { 4 };
                        let rep = (*out_c * fct) / (*in_c);
                        let next_t = if *tus { 2 * cur_t - 1 } else { cur_t };
                        let next_h = cur_h * 2;
                        let next_w = cur_w * 2;
                        let mut next = vec![0u16; b * next_t * next_h * next_w * (*out_c)];

                        for bi in 0..b {
                            for ti in 0..cur_t {
                                for yi in 0..cur_h {
                                    for xi in 0..cur_w {
                                        let vox = ((bi * cur_t + ti) * cur_h + yi) * cur_w + xi;
                                        let m_vox = &conv_h
                                            [vox * (*out_c * fct)..(vox + 1) * (*out_c * fct)];
                                        let s_vox = &cur[vox * (*in_c)..(vox + 1) * (*in_c)];
                                        if *tus && ti == 0 {
                                            // Frame 0 uses first half `chunk(2, dim=C)` (`4 * out_c`) -> `(c, 2, 2)`
                                            for co in 0..(*out_c) {
                                                for sy in 0..2 {
                                                    for sx in 0..2 {
                                                        let ch = (co * 2 + sy) * 2 + sx;
                                                        let mv =
                                                            bf16::from_bits(m_vox[ch]).to_f32();
                                                        let sv = bf16::from_bits(s_vox[ch / rep])
                                                            .to_f32();
                                                        let d_idx = (((bi * next_t) * next_h
                                                            + (2 * yi + sy))
                                                            * next_w
                                                            + (2 * xi + sx))
                                                            * (*out_c)
                                                            + co;
                                                        next[d_idx] =
                                                            bf16::from_f32(mv + sv).to_bits();
                                                    }
                                                }
                                            }
                                        } else if *tus {
                                            for co in 0..(*out_c) {
                                                for st_i in 0..2 {
                                                    let ot = 1 + 2 * (ti - 1) + st_i;
                                                    for sy in 0..2 {
                                                        for sx in 0..2 {
                                                            let ch =
                                                                ((co * 2 + st_i) * 2 + sy) * 2 + sx;
                                                            let mv =
                                                                bf16::from_bits(m_vox[ch]).to_f32();
                                                            let sv =
                                                                bf16::from_bits(s_vox[ch / rep])
                                                                    .to_f32();
                                                            let d_idx = (((bi * next_t + ot)
                                                                * next_h
                                                                + (2 * yi + sy))
                                                                * next_w
                                                                + (2 * xi + sx))
                                                                * (*out_c)
                                                                + co;
                                                            next[d_idx] =
                                                                bf16::from_f32(mv + sv).to_bits();
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            for co in 0..(*out_c) {
                                                for sy in 0..2 {
                                                    for sx in 0..2 {
                                                        let ch = (co * 2 + sy) * 2 + sx;
                                                        let mv =
                                                            bf16::from_bits(m_vox[ch]).to_f32();
                                                        let sv = bf16::from_bits(s_vox[ch / rep])
                                                            .to_f32();
                                                        let d_idx = (((bi * next_t + ti) * next_h
                                                            + (2 * yi + sy))
                                                            * next_w
                                                            + (2 * xi + sx))
                                                            * (*out_c)
                                                            + co;
                                                        next[d_idx] =
                                                            bf16::from_f32(mv + sv).to_bits();
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cur = next;
                        cur_t = next_t;
                        cur_h = next_h;
                        cur_w = next_w;
                    }
                }
            }
        }

        let tail = Self::apply_hy_norm(
            &self.backend,
            &dec.norm_out,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            true,
            &im2col_vmm,
            &out_vmm,
        )?;
        let (out_3, _, _, _) = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &dec.conv_out,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalReplicateAll,
            &im2col_vmm,
            &out_vmm,
        )?;
        Ok(ndhwc_bf16_to_bcthw_f32(&out_3, b, cur_t, cur_h, cur_w, 3))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_tiled_3d_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        tile_t: usize,
        tile_h: usize,
        tile_w: usize,
        overlap_t: usize,
        overlap_h: usize,
        overlap_w: usize,
    ) -> Result<Vec<f32>> {
        let sp = self.spatial_ratio();
        let t_vid = 4 * t_lat.saturating_sub(1) + 1;
        let z_c = self.z_channels();
        crate::tiled_nd::tiled_scale_multidim_f32(
            z_bcthw,
            &[b, z_c, t_lat, h_lat, w_lat],
            &[t_vid, h_lat * sp, w_lat * sp],
            3,
            &[tile_t.max(1), tile_h.max(4), tile_w.max(4)],
            &[overlap_t, overlap_h, overlap_w],
            &[if t_lat == 1 { 1.0 } else { 4.0 }, sp as f64, sp as f64],
            |tile_in, t_sh| {
                let (tb, _, tt, th, tw) = (t_sh[0], t_sh[1], t_sh[2], t_sh[3], t_sh[4]);
                let to = 4 * tt.saturating_sub(1) + 1;
                let out = self.decode_host_f32(tile_in, tb, tt, th, tw)?;
                Ok((out, vec![to, th * sp, tw * sp]))
            },
        )
    }

    /// Encodes `[B, 3, T_px, H_px, W_px]` RGB video (`T_px = 4*k + 1`) into scaled `[B, z_ch, T_lat, H_lat, W_lat]`.
    pub fn encode_host_f32(
        &mut self,
        x_bcthw: &[f32],
        b: usize,
        t_px: usize,
        h_px: usize,
        w_px: usize,
    ) -> Result<Vec<f32>> {
        let Some(enc) = self.encoder.clone() else {
            bail!("HunyuanVideo VAE checkpoint does not contain encoder weights");
        };
        if x_bcthw.len() != b * 3 * t_px * h_px * w_px {
            bail!("HunyuanVideoVaeEngine::encode_host_f32 input len mismatch");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur_t = t_px;
        let mut cur_h = h_px;
        let mut cur_w = w_px;
        let mut cur = bcthw_f32_to_ndhwc_bf16(x_bcthw, b, 3, t_px, h_px, w_px, 1.0);

        let max_buf_bytes = (b * t_px * h_px * w_px * 128 * 2).max(IM2COL_TILE_CAP_BYTES);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, max_buf_bytes)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_buf_bytes)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        cur = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &enc.conv_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalReplicateAll,
            &im2col_vmm,
            &out_vmm,
        )?
        .0;

        for (blks, ds_opt) in &enc.down_stages {
            for rb in blks {
                cur = Self::exec_hy_resblock(
                    &self.backend,
                    rb,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    &im2col_vmm,
                    &out_vmm,
                )?;
            }
            if let Some(ds) = ds_opt {
                match ds {
                    HyDownOp::StridedConv { st: st_d, conv } => {
                        let (next, nt, nh, nw) = exec_conv3d_ndhwc_gpu(
                            &self.backend,
                            conv,
                            w_base,
                            &cur,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            PadMode3d::CausalReplicateAsymDown { st: *st_d },
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        cur = next;
                        cur_t = nt;
                        cur_h = nh;
                        cur_w = nw;
                    }
                    HyDownOp::Hy15SpaceToChannel {
                        in_c,
                        out_c,
                        tds,
                        conv,
                    } => {
                        let (conv_h, _, _, _) = exec_conv3d_ndhwc_gpu(
                            &self.backend,
                            conv,
                            w_base,
                            &cur,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            PadMode3d::CausalReplicateAll,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        let next_t = if *tds { 1 + (cur_t - 1) / 2 } else { cur_t };
                        let next_h = cur_h / 2;
                        let next_w = cur_w / 2;
                        let conv_c = conv.c_out;
                        let mut next = vec![0u16; b * next_t * next_h * next_w * (*out_c)];

                        for bi in 0..b {
                            for ot in 0..next_t {
                                for oy in 0..next_h {
                                    for ox in 0..next_w {
                                        let dst = &mut next[(((bi * next_t + ot) * next_h + oy)
                                            * next_w
                                            + ox)
                                            * (*out_c)
                                            ..(((bi * next_t + ot) * next_h + oy) * next_w
                                                + ox
                                                + 1)
                                                * (*out_c)];
                                        if *tds && ot == 0 {
                                            // Frame 0: `h0` (`4 * conv_c`) duplicated `[h0, h0]`, shortcut grouped mean over `(g, 4)`
                                            let g = (*in_c * 4) / (*out_c);
                                            let inv_g = 1.0f32 / (g as f32);
                                            for c_sub in 0..conv_c {
                                                for sy in 0..2 {
                                                    for sx in 0..2 {
                                                        let ch4 = (c_sub * 2 + sy) * 2 + sx;
                                                        let hv = bf16::from_bits(
                                                            conv_h[(((bi * cur_t) * cur_h
                                                                + (2 * oy + sy))
                                                                * cur_w
                                                                + (2 * ox + sx))
                                                                * conv_c
                                                                + c_sub],
                                                        )
                                                        .to_f32();
                                                        dst[ch4] = bf16::from_f32(hv).to_bits();
                                                        dst[4 * conv_c + ch4] =
                                                            bf16::from_f32(hv).to_bits();
                                                    }
                                                }
                                            }
                                            for co in 0..(*out_c) {
                                                let mut s_acc = 0.0f32;
                                                for gi in 0..g {
                                                    let flat = co * g + gi;
                                                    let sc = flat / 4;
                                                    let sy = (flat / 2) % 2;
                                                    let sx = flat % 2;
                                                    s_acc += bf16::from_bits(
                                                        cur[(((bi * cur_t) * cur_h
                                                            + (2 * oy + sy))
                                                            * cur_w
                                                            + (2 * ox + sx))
                                                            * (*in_c)
                                                            + sc],
                                                    )
                                                    .to_f32();
                                                }
                                                dst[co] = bf16::from_f32(
                                                    bf16::from_bits(dst[co]).to_f32()
                                                        + s_acc * inv_g,
                                                )
                                                .to_bits();
                                            }
                                        } else if *tds {
                                            let t_base = 1 + 2 * (ot - 1);
                                            let g = (*in_c * 8) / (*out_c);
                                            let inv_g = 1.0f32 / (g as f32);
                                            for co in 0..(*out_c) {
                                                let cc = co / 8;
                                                let rem8 = co % 8;
                                                let st_i = rem8 / 4;
                                                let sy = (rem8 / 2) % 2;
                                                let sx = rem8 % 2;
                                                let hv = bf16::from_bits(
                                                    conv_h[(((bi * cur_t + (t_base + st_i))
                                                        * cur_h
                                                        + (2 * oy + sy))
                                                        * cur_w
                                                        + (2 * ox + sx))
                                                        * conv_c
                                                        + cc],
                                                )
                                                .to_f32();
                                                let mut s_acc = 0.0f32;
                                                for gi in 0..g {
                                                    let flat = co * g + gi;
                                                    let sc = flat / 8;
                                                    let r8 = flat % 8;
                                                    let dst_t = r8 / 4;
                                                    let dsy = (r8 / 2) % 2;
                                                    let dsx = r8 % 2;
                                                    s_acc += bf16::from_bits(
                                                        cur[(((bi * cur_t + (t_base + dst_t))
                                                            * cur_h
                                                            + (2 * oy + dsy))
                                                            * cur_w
                                                            + (2 * ox + dsx))
                                                            * (*in_c)
                                                            + sc],
                                                    )
                                                    .to_f32();
                                                }
                                                dst[co] =
                                                    bf16::from_f32(hv + s_acc * inv_g).to_bits();
                                            }
                                        } else {
                                            let g = (*in_c * 4) / (*out_c);
                                            let inv_g = 1.0f32 / (g as f32);
                                            for co in 0..(*out_c) {
                                                let cc = co / 4;
                                                let sy = (co / 2) % 2;
                                                let sx = co % 2;
                                                let hv = bf16::from_bits(
                                                    conv_h[(((bi * cur_t + ot) * cur_h
                                                        + (2 * oy + sy))
                                                        * cur_w
                                                        + (2 * ox + sx))
                                                        * conv_c
                                                        + cc],
                                                )
                                                .to_f32();
                                                let mut s_acc = 0.0f32;
                                                for gi in 0..g {
                                                    let flat = co * g + gi;
                                                    let sc = flat / 4;
                                                    let dsy = (flat / 2) % 2;
                                                    let dsx = flat % 2;
                                                    s_acc += bf16::from_bits(
                                                        cur[(((bi * cur_t + ot) * cur_h
                                                            + (2 * oy + dsy))
                                                            * cur_w
                                                            + (2 * ox + dsx))
                                                            * (*in_c)
                                                            + sc],
                                                    )
                                                    .to_f32();
                                                }
                                                dst[co] =
                                                    bf16::from_f32(hv + s_acc * inv_g).to_bits();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cur = next;
                        cur_t = next_t;
                        cur_h = next_h;
                        cur_w = next_w;
                    }
                }
            }
        }

        cur = Self::exec_hy_resblock(
            &self.backend,
            &enc.mid1,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        let normed_mid = Self::apply_hy_norm(
            &self.backend,
            &enc.mid_attn.norm,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            false,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = exec_single_head_attn_ndhwc_gpu(
            &self.backend,
            &enc.mid_attn.q,
            &enc.mid_attn.k,
            &enc.mid_attn.v,
            &enc.mid_attn.proj_out,
            w_base,
            &normed_mid,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = Self::exec_hy_resblock(
            &self.backend,
            &enc.mid2,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;

        let pre_out = cur.clone();
        let tail = Self::apply_hy_norm(
            &self.backend,
            &enc.norm_out,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            true,
            &im2col_vmm,
            &out_vmm,
        )?;
        let (mut moments, _, _, _) = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &enc.conv_out,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalReplicateAll,
            &im2col_vmm,
            &out_vmm,
        )?;
        if enc.is_hy15 {
            // HY1.5 `out = conv_out(tail) + x.view(B, 64, 16, T, H, W).mean(dim=2)`
            let g = enc.conv_out.c_in / enc.double_z_channels;
            let inv_g = 1.0f32 / (g as f32);
            moments
                .par_chunks_mut(enc.double_z_channels)
                .zip(pre_out.par_chunks(enc.conv_out.c_in))
                .for_each(|(m_row, x_row)| {
                    for co in 0..enc.double_z_channels {
                        let mut s = 0.0f32;
                        for gi in 0..g {
                            s += bf16::from_bits(x_row[co * g + gi]).to_f32();
                        }
                        m_row[co] = bf16::from_f32(bf16::from_bits(m_row[co]).to_f32() + s * inv_g)
                            .to_bits();
                    }
                });
        }
        if let Some(qc) = &enc.quant_conv {
            moments = exec_conv3d_ndhwc_gpu(
                &self.backend,
                qc,
                w_base,
                &moments,
                b,
                cur_t,
                cur_h,
                cur_w,
                PadMode3d::CausalReplicateAll,
                &im2col_vmm,
                &out_vmm,
            )?
            .0;
        }

        let mut z_out = vec![0.0f32; b * enc.z_channels * cur_t * cur_h * cur_w];
        for bi in 0..b {
            for ti in 0..cur_t {
                for yi in 0..cur_h {
                    for xi in 0..cur_w {
                        let sb =
                            (((bi * cur_t + ti) * cur_h + yi) * cur_w + xi) * enc.double_z_channels;
                        for ci in 0..enc.z_channels {
                            z_out[(((bi * enc.z_channels + ci) * cur_t + ti) * cur_h + yi)
                                * cur_w
                                + xi] =
                                bf16::from_bits(moments[sb + ci]).to_f32() * enc.scale_factor;
                        }
                    }
                }
            }
        }
        Ok(z_out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "hunyuan_video_vae",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for HunyuanVideoVaeEngine {
    fn stage_name(&self) -> &str {
        "hunyuan_video_vae"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = park_vmm_with_mirror(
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

// ============================================================================
// 2. `SeedVr2VaeEngine` (`ema_vae_fp16.safetensors` -- `16ch`, `4x8x8`, `0.9152`)
// ============================================================================

#[derive(Debug, Clone)]
struct SeedVrRes3d {
    norm1: GroupNormSpec,
    conv1: Conv3dSpec,
    norm2: GroupNormSpec,
    conv2: Conv3dSpec,
    shortcut: Option<Conv3dSpec>,
}

#[derive(Debug, Clone)]
struct SeedVrUpsample3d {
    tr: usize,
    sr: usize,
    out_c: usize,
    upscale_conv: Conv3dSpec, // 1x1x1 [out_c * tr * sr * sr, out_c]
    conv: Conv3dSpec,         // 3x3x3 [out_c, out_c]
}

#[derive(Debug, Clone)]
struct SeedVrMidAttn2d {
    norm: GroupNormSpec,
    q: Conv3dSpec,
    k: Conv3dSpec,
    v: Conv3dSpec,
    proj_out: Conv3dSpec,
}

pub struct SeedVr2VaeEngine {
    backend: Arc<CudaBackend>,
    dec_conv_in: Conv3dSpec,
    dec_mid1: SeedVrRes3d,
    dec_mid_attn: SeedVrMidAttn2d,
    dec_mid2: SeedVrRes3d,
    dec_ups: Vec<(Vec<SeedVrRes3d>, Option<SeedVrUpsample3d>)>,
    dec_norm_out: GroupNormSpec,
    dec_conv_out: Conv3dSpec,
    enc: Option<(
        Conv3dSpec,
        Vec<(Vec<SeedVrRes3d>, Option<(usize, Conv3dSpec)>)>,
        SeedVrRes3d,
        SeedVrMidAttn2d,
        SeedVrRes3d,
        GroupNormSpec,
        Conv3dSpec,
    )>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
}

impl SeedVr2VaeEngine {
    pub const SCALE_FACTOR: f32 = 0.9152;

    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        let mut builder = BlobBuilder::with_capacity(256 << 20);

        let pack_rb = |pfx: &str, b: &mut BlobBuilder| -> Result<SeedVrRes3d> {
            let shortcut = if st.contains(&format!("{pfx}.conv_shortcut.weight")) {
                Some(pack_conv3d_bf16(&st, &format!("{pfx}.conv_shortcut"), b)?)
            } else {
                None
            };
            Ok(SeedVrRes3d {
                norm1: pack_groupnorm_f32(&st, &format!("{pfx}.norm1"), 32, 1e-6, b)?,
                conv1: pack_conv3d_bf16(&st, &format!("{pfx}.conv1"), b)?,
                norm2: pack_groupnorm_f32(&st, &format!("{pfx}.norm2"), 32, 1e-6, b)?,
                conv2: pack_conv3d_bf16(&st, &format!("{pfx}.conv2"), b)?,
                shortcut,
            })
        };
        let pack_attn = |pfx: &str, b: &mut BlobBuilder| -> Result<SeedVrMidAttn2d> {
            Ok(SeedVrMidAttn2d {
                norm: pack_groupnorm_f32(&st, &format!("{pfx}.group_norm"), 32, 1e-6, b)?,
                q: pack_conv3d_bf16(&st, &format!("{pfx}.to_q"), b)?,
                k: pack_conv3d_bf16(&st, &format!("{pfx}.to_k"), b)?,
                v: pack_conv3d_bf16(&st, &format!("{pfx}.to_v"), b)?,
                proj_out: pack_conv3d_bf16(&st, &format!("{pfx}.to_out.0"), b)?,
            })
        };

        let dec_conv_in = pack_conv3d_bf16(&st, "decoder.conv_in", &mut builder)?;
        let dec_mid1 = pack_rb("decoder.mid_block.resnets.0", &mut builder)?;
        let dec_mid_attn = pack_attn("decoder.mid_block.attentions.0", &mut builder)?;
        let dec_mid2 = pack_rb("decoder.mid_block.resnets.1", &mut builder)?;

        let mut dec_ups = Vec::new();
        let mut lvl = 0usize;
        while st.contains(&format!("decoder.up_blocks.{lvl}.resnets.0.conv1.weight")) {
            let mut blks = Vec::new();
            let mut bi = 0usize;
            while st.contains(&format!(
                "decoder.up_blocks.{lvl}.resnets.{bi}.conv1.weight"
            )) {
                blks.push(pack_rb(
                    &format!("decoder.up_blocks.{lvl}.resnets.{bi}"),
                    &mut builder,
                )?);
                bi += 1;
            }
            let up = if st.contains(&format!(
                "decoder.up_blocks.{lvl}.upsamplers.0.upscale_conv.weight"
            )) {
                let usc = pack_conv3d_bf16(
                    &st,
                    &format!("decoder.up_blocks.{lvl}.upsamplers.0.upscale_conv"),
                    &mut builder,
                )?;
                let conv = pack_conv3d_bf16(
                    &st,
                    &format!("decoder.up_blocks.{lvl}.upsamplers.0.conv"),
                    &mut builder,
                )?;
                let out_c = conv.c_out;
                let ratio_vol = usc.c_out / out_c;
                let tr = if ratio_vol == 8 { 2usize } else { 1usize };
                Some(SeedVrUpsample3d {
                    tr,
                    sr: 2,
                    out_c,
                    upscale_conv: usc,
                    conv,
                })
            } else {
                None
            };
            dec_ups.push((blks, up));
            lvl += 1;
        }
        let dec_norm_out =
            pack_groupnorm_f32(&st, "decoder.conv_norm_out", 32, 1e-6, &mut builder)?;
        let dec_conv_out = pack_conv3d_bf16(&st, "decoder.conv_out", &mut builder)?;

        let enc = if st.contains("encoder.conv_in.weight") {
            let e_in = pack_conv3d_bf16(&st, "encoder.conv_in", &mut builder)?;
            let mut downs = Vec::new();
            let mut dl = 0usize;
            while st.contains(&format!("encoder.down_blocks.{dl}.resnets.0.conv1.weight")) {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while st.contains(&format!(
                    "encoder.down_blocks.{dl}.resnets.{bi}.conv1.weight"
                )) {
                    blks.push(pack_rb(
                        &format!("encoder.down_blocks.{dl}.resnets.{bi}"),
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let ds = if st.contains(&format!(
                    "encoder.down_blocks.{dl}.downsamplers.0.conv.weight"
                )) {
                    let c = pack_conv3d_bf16(
                        &st,
                        &format!("encoder.down_blocks.{dl}.downsamplers.0.conv"),
                        &mut builder,
                    )?;
                    let st_d = if c.kt >= 3 { 2usize } else { 1usize };
                    Some((st_d, c))
                } else {
                    None
                };
                downs.push((blks, ds));
                dl += 1;
            }
            let em1 = pack_rb("encoder.mid_block.resnets.0", &mut builder)?;
            let ema = pack_attn("encoder.mid_block.attentions.0", &mut builder)?;
            let em2 = pack_rb("encoder.mid_block.resnets.1", &mut builder)?;
            let eno = pack_groupnorm_f32(&st, "encoder.conv_norm_out", 32, 1e-6, &mut builder)?;
            let eco = pack_conv3d_bf16(&st, "encoder.conv_out", &mut builder)?;
            Some((e_in, downs, em1, ema, em2, eno, eco))
        } else {
            None
        };

        let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
        let weights_mirror = None;
        let _ = std::mem::size_of::<Conv2dNhwcSpec>();

        Ok(Self {
            backend: Arc::clone(backend),
            dec_conv_in,
            dec_mid1,
            dec_mid_attn,
            dec_mid2,
            dec_ups,
            dec_norm_out,
            dec_conv_out,
            enc,
            weights_vmm,
            weights_mirror,
            parked: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_res(
        backend: &CudaBackend,
        rb: &SeedVrRes3d,
        w_base: *const u8,
        x: &[u16],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        im2col_vmm: &VmmAllocation,
        out_vmm: &VmmAllocation,
    ) -> Result<Vec<u16>> {
        let h1 = run_groupnorm_3d_gpu(
            backend,
            &rb.norm1,
            w_base,
            x,
            b,
            t * h * w,
            true,
            im2col_vmm,
            out_vmm,
        )?;
        let (c1, _, _, _) = exec_conv3d_ndhwc_gpu(
            backend,
            &rb.conv1,
            w_base,
            &h1,
            b,
            t,
            h,
            w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            im2col_vmm,
            out_vmm,
        )?;
        let h2 = run_groupnorm_3d_gpu(
            backend,
            &rb.norm2,
            w_base,
            &c1,
            b,
            t * h * w,
            true,
            im2col_vmm,
            out_vmm,
        )?;
        let (mut c2, _, _, _) = exec_conv3d_ndhwc_gpu(
            backend,
            &rb.conv2,
            w_base,
            &h2,
            b,
            t,
            h,
            w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            im2col_vmm,
            out_vmm,
        )?;
        let skip = if let Some(sc) = &rb.shortcut {
            exec_conv3d_ndhwc_gpu(
                backend,
                sc,
                w_base,
                x,
                b,
                t,
                h,
                w,
                PadMode3d::CausalRepeatFirstZeroSpatial,
                im2col_vmm,
                out_vmm,
            )?
            .0
        } else {
            x.to_vec()
        };
        c2.par_iter_mut().zip(skip.par_iter()).for_each(|(d, &s)| {
            *d = bf16::from_f32(bf16::from_bits(*d).to_f32() + bf16::from_bits(s).to_f32())
                .to_bits();
        });
        Ok(c2)
    }

    pub fn decode_host_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        if z_bcthw.len() != b * 16 * t_lat * h_lat * w_lat {
            bail!("SeedVr2VaeEngine::decode_host_f32 expected [B, 16, T, H, W]");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur_t = t_lat;
        let mut cur_h = h_lat;
        let mut cur_w = w_lat;
        let mut cur = bcthw_f32_to_ndhwc_bf16(
            z_bcthw,
            b,
            16,
            t_lat,
            h_lat,
            w_lat,
            1.0f32 / Self::SCALE_FACTOR,
        );

        let max_vox = b * (4 * t_lat) * (8 * h_lat) * (8 * w_lat);
        let max_buf = (max_vox * 256 * 2)
            .max(b * t_lat * h_lat * w_lat * 4096 * 2)
            .max(IM2COL_TILE_CAP_BYTES);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, max_buf)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_buf)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        cur = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &self.dec_conv_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            &im2col_vmm,
            &out_vmm,
        )?
        .0;
        cur = Self::exec_res(
            &self.backend,
            &self.dec_mid1,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        // Per-frame 2D spatial self-attention `rearrange("b c t h w -> (b t) c h w")`!
        let normed = run_groupnorm_3d_gpu(
            &self.backend,
            &self.dec_mid_attn.norm,
            w_base,
            &cur,
            b * cur_t,
            cur_h * cur_w,
            false,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = exec_single_head_attn_ndhwc_gpu(
            &self.backend,
            &self.dec_mid_attn.q,
            &self.dec_mid_attn.k,
            &self.dec_mid_attn.v,
            &self.dec_mid_attn.proj_out,
            w_base,
            &normed,
            &cur,
            b * cur_t,
            cur_h * cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = Self::exec_res(
            &self.backend,
            &self.dec_mid2,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;

        for (blks, up_opt) in self.dec_ups.clone() {
            for rb in &blks {
                cur = Self::exec_res(
                    &self.backend,
                    rb,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    &im2col_vmm,
                    &out_vmm,
                )?;
            }
            if let Some(up) = up_opt {
                let (usc, _, _, _) = exec_conv3d_ndhwc_gpu(
                    &self.backend,
                    &up.upscale_conv,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    PadMode3d::CausalRepeatFirstZeroSpatial,
                    &im2col_vmm,
                    &out_vmm,
                )?;
                let trim_t = usize::from(up.tr == 2);
                let next_t = cur_t * up.tr - trim_t;
                let next_h = cur_h * up.sr;
                let next_w = cur_w * up.sr;
                let mut shuf = vec![0u16; b * next_t * next_h * next_w * up.out_c];
                let c_usc = up.upscale_conv.c_out;

                for bi in 0..b {
                    for ti in 0..cur_t {
                        for yi in 0..cur_h {
                            for xi in 0..cur_w {
                                let src = &usc[(((bi * cur_t + ti) * cur_h + yi) * cur_w + xi)
                                    * c_usc
                                    ..(((bi * cur_t + ti) * cur_h + yi) * cur_w + xi + 1) * c_usc];
                                for co in 0..up.out_c {
                                    for st_i in 0..up.tr {
                                        let ot_raw = ti * up.tr + st_i;
                                        if ot_raw < trim_t {
                                            continue;
                                        }
                                        let ot = ot_raw - trim_t;
                                        for sy in 0..up.sr {
                                            for sx in 0..up.sr {
                                                let ch =
                                                    ((co * up.tr + st_i) * up.sr + sy) * up.sr + sx;
                                                shuf[(((bi * next_t + ot) * next_h
                                                    + (yi * up.sr + sy))
                                                    * next_w
                                                    + (xi * up.sr + sx))
                                                    * up.out_c
                                                    + co] = src[ch];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cur_t = next_t;
                cur_h = next_h;
                cur_w = next_w;
                cur = exec_conv3d_ndhwc_gpu(
                    &self.backend,
                    &up.conv,
                    w_base,
                    &shuf,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    PadMode3d::CausalRepeatFirstZeroSpatial,
                    &im2col_vmm,
                    &out_vmm,
                )?
                .0;
            }
        }

        let tail = run_groupnorm_3d_gpu(
            &self.backend,
            &self.dec_norm_out,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            true,
            &im2col_vmm,
            &out_vmm,
        )?;
        let (out_3, _, _, _) = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &self.dec_conv_out,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            &im2col_vmm,
            &out_vmm,
        )?;
        Ok(ndhwc_bf16_to_bcthw_f32(&out_3, b, cur_t, cur_h, cur_w, 3))
    }

    pub fn encode_host_f32(
        &mut self,
        x_bcthw: &[f32],
        b: usize,
        t_px: usize,
        h_px: usize,
        w_px: usize,
    ) -> Result<Vec<f32>> {
        let Some((e_in, downs, em1, ema, em2, eno, eco)) = self.enc.clone() else {
            bail!("SeedVR2 VAE checkpoint does not contain encoder weights");
        };
        if x_bcthw.len() != b * 3 * t_px * h_px * w_px {
            bail!("SeedVr2VaeEngine::encode_host_f32 input len mismatch");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur_t = t_px;
        let mut cur_h = h_px;
        let mut cur_w = w_px;
        let mut cur = bcthw_f32_to_ndhwc_bf16(x_bcthw, b, 3, t_px, h_px, w_px, 1.0);
        let max_buf = (b * t_px * h_px * w_px * 128 * 2).max(IM2COL_TILE_CAP_BYTES);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, max_buf)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_buf)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        cur = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &e_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            &im2col_vmm,
            &out_vmm,
        )?
        .0;

        for (blks, ds_opt) in &downs {
            for rb in blks {
                cur = Self::exec_res(
                    &self.backend,
                    rb,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    &im2col_vmm,
                    &out_vmm,
                )?;
            }
            if let Some((st_d, c_ds)) = ds_opt {
                let (next, nt, nh, nw) = exec_conv3d_ndhwc_gpu(
                    &self.backend,
                    c_ds,
                    w_base,
                    &cur,
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    PadMode3d::CausalRepeatFirstZeroAsymDown { st: *st_d },
                    &im2col_vmm,
                    &out_vmm,
                )?;
                cur = next;
                cur_t = nt;
                cur_h = nh;
                cur_w = nw;
            }
        }

        cur = Self::exec_res(
            &self.backend,
            &em1,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        let normed = run_groupnorm_3d_gpu(
            &self.backend,
            &ema.norm,
            w_base,
            &cur,
            b * cur_t,
            cur_h * cur_w,
            false,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = exec_single_head_attn_ndhwc_gpu(
            &self.backend,
            &ema.q,
            &ema.k,
            &ema.v,
            &ema.proj_out,
            w_base,
            &normed,
            &cur,
            b * cur_t,
            cur_h * cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = Self::exec_res(
            &self.backend,
            &em2,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            &im2col_vmm,
            &out_vmm,
        )?;

        let tail = run_groupnorm_3d_gpu(
            &self.backend,
            &eno,
            w_base,
            &cur,
            b,
            cur_t * cur_h * cur_w,
            true,
            &im2col_vmm,
            &out_vmm,
        )?;
        let (moments, _, _, _) = exec_conv3d_ndhwc_gpu(
            &self.backend,
            &eco,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            PadMode3d::CausalRepeatFirstZeroSpatial,
            &im2col_vmm,
            &out_vmm,
        )?;

        let mut z_out = vec![0.0f32; b * 16 * cur_t * cur_h * cur_w];
        for bi in 0..b {
            for ti in 0..cur_t {
                for yi in 0..cur_h {
                    for xi in 0..cur_w {
                        let sb = (((bi * cur_t + ti) * cur_h + yi) * cur_w + xi) * eco.c_out;
                        for ci in 0..16 {
                            z_out[(((bi * 16 + ci) * cur_t + ti) * cur_h + yi) * cur_w + xi] =
                                bf16::from_bits(moments[sb + ci]).to_f32() * Self::SCALE_FACTOR;
                        }
                    }
                }
            }
        }
        Ok(z_out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "seedvr2_video_vae",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for SeedVr2VaeEngine {
    fn stage_name(&self) -> &str {
        "seedvr2_video_vae"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = park_vmm_with_mirror(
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
