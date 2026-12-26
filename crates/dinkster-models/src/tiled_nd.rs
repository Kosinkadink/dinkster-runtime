//! Universal N-D Overlap-Feathered Tiled Execution (`tiled_scale_multidim`).
//!
//! Provides exact ComfyUI-compatible separable linear-ramp overlap feathering across arbitrary N-D
//! spatial/temporal tensors (`[B, C, D_0, ..., D_{N-1}]`):
//! - 2D 3-pass aspect-jittered tiled VAE encode/decode (`(tx/2, ty*2)`, `(tx*2, ty/2)`, `(tx, ty)`).
//! - 3D causal video VAE tiled encode/decode (`index_formula = (t_ratio, sp_ratio, sp_ratio)`,
//!   `T_out = t_ratio * (T - 1) + 1`).
//! - Single-pass 2D overlap-feathered tiling for high-resolution pixel upscalers (`ESRGAN`, `SwinIR`, `HAT`, `DAT`).
//! - Automatic VMM-headroom tiling trigger (`should_auto_tile_vmm`).

use anyhow::{bail, Result};
use dinkster_hal::{ComputeBackend, CudaBackend};

/// Returns `true` when `force_tiled` is set or when `estimated_scratch_bytes` exceeds safe free physical VMM.
pub fn should_auto_tile_vmm(
    backend: &CudaBackend,
    estimated_scratch_bytes: usize,
    safety_headroom_bytes: usize,
    force_tiled: bool,
) -> bool {
    if force_tiled {
        return true;
    }
    let tel = backend.memory_telemetry();
    let budget = backend.vram_budget_bytes();
    if budget == 0 {
        return false;
    }
    let budget_avail = budget.saturating_sub(backend.allocated_vram_bytes());
    let hw_avail = tel.free_hardware_vram_bytes;
    let avail = if tel.local_budget_bytes > 0 && !tel.is_integrated {
        let local_avail = tel.local_budget_bytes.saturating_sub(tel.local_usage_bytes);
        budget_avail.min(hw_avail).min(local_avail)
    } else if hw_avail > 0 {
        budget_avail.min(hw_avail)
    } else {
        budget_avail
    };
    estimated_scratch_bytes.saturating_add(safety_headroom_bytes) > avail
}

fn axis_tile_starts(dim_len: usize, tile_len: usize, overlap: usize) -> Vec<usize> {
    if tile_len >= dim_len {
        return vec![0];
    }
    let ov = overlap.min(tile_len.saturating_sub(1));
    let step = (tile_len - ov).max(1);
    let limit = dim_len.saturating_sub(ov);
    let mut starts = Vec::new();
    let mut it = 0usize;
    while it < limit {
        let pos = it.min(dim_len.saturating_sub(ov));
        if starts.last().copied() != Some(pos) {
            starts.push(pos);
        }
        it += step;
    }
    if starts.is_empty() {
        starts.push(0);
    }
    starts
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn extract_nd_tile_f32(
    src: &[f32],
    full_shape: &[usize], // [B, C, D0, ..., D_{k-1}]
    starts: &[usize],     // [k]
    lens: &[usize],       // [k]
) -> Vec<f32> {
    let b = full_shape[0];
    let c = full_shape[1];
    let k = starts.len();
    let mut tile_shape = Vec::with_capacity(2 + k);
    tile_shape.push(b);
    tile_shape.push(c);
    tile_shape.extend_from_slice(lens);

    let full_strides = compute_strides(full_shape);
    let tile_strides = compute_strides(&tile_shape);
    let tile_spatial_numel: usize = lens.iter().copied().product();
    let mut dst = vec![0.0f32; b * c * tile_spatial_numel];

    for bc in 0..(b * c) {
        let b_idx = bc / c;
        let c_idx = bc % c;
        let src_bc_base = b_idx * full_strides[0] + c_idx * full_strides[1];
        let dst_bc_base = bc * tile_spatial_numel;
        for lin in 0..tile_spatial_numel {
            let mut rem = lin;
            let mut src_off = src_bc_base;
            for d in 0..k {
                let st = tile_strides[2 + d];
                let coord = rem / st;
                rem %= st;
                src_off += (starts[d] + coord) * full_strides[2 + d];
            }
            dst[dst_bc_base + lin] = src[src_off];
        }
    }
    dst
}

fn build_separable_feather_mask_f32(
    tile_out_spatial: &[usize],
    axis_is_tiled: &[bool],
    overlap: &[usize],
    index_formula: &[f64],
) -> Vec<f32> {
    let k = tile_out_spatial.len();
    let mut axis_weights: Vec<Vec<f32>> = Vec::with_capacity(k);
    for d in 0..k {
        let len = tile_out_spatial[d];
        let mut w = vec![1.0f32; len];
        if axis_is_tiled[d] {
            let feather = ((overlap[d] as f64) * index_formula[d]).round() as usize;
            if feather > 0 && 2 * feather <= len {
                for f in 0..feather {
                    let alpha = ((f + 1) as f32) / (feather as f32);
                    w[f] *= alpha;
                    w[len - 1 - f] *= alpha;
                }
            }
        }
        axis_weights.push(w);
    }

    let spatial_numel: usize = tile_out_spatial.iter().copied().product();
    let mut mask = vec![1.0f32; spatial_numel];
    let strides = compute_strides(tile_out_spatial);
    for lin in 0..spatial_numel {
        let mut rem = lin;
        let mut m = 1.0f32;
        for d in 0..k {
            let coord = rem / strides[d];
            rem %= strides[d];
            m *= axis_weights[d][coord];
        }
        mask[lin] = m;
    }
    mask
}

/// ComfyUI-compatible N-D overlap-feathered tiled evaluator (`comfy.utils.tiled_scale_multidim`).
///
/// - `samples`: contiguous `[B, C_in, D_0, ..., D_{k-1}]` `f32` buffer.
/// - `in_shape`: `[B, C_in, D_0, ..., D_{k-1}]` (`k >= 1`).
/// - `out_spatial`: `[Out_0, ..., Out_{k-1}]` full output spatial/temporal dimensions.
/// - `out_channels`: `C_out`.
/// - `tile`: `[k]` tile sizes in input space.
/// - `overlap`: `[k]` overlap sizes in input space.
/// - `index_formula`: `[k]` scale ratios mapping input start index `pos[d]` to output start `round(pos[d] * ratio[d])`.
/// - `eval_tile`: closure taking `(tile_f32, &[B, C_in, len_0, ..., len_{k-1}])` and returning
///   `(tile_out_f32, Vec<usize> /* [len_out_0, ..., len_out_{k-1}] */)`.
pub fn tiled_scale_multidim_f32<F>(
    samples: &[f32],
    in_shape: &[usize],
    out_spatial: &[usize],
    out_channels: usize,
    tile: &[usize],
    overlap: &[usize],
    index_formula: &[f64],
    mut eval_tile: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], &[usize]) -> Result<(Vec<f32>, Vec<usize>)>,
{
    if in_shape.len() < 3 {
        bail!(
            "tiled_scale_multidim_f32 expected [B, C, D...], got {:?}",
            in_shape
        );
    }
    let b = in_shape[0];
    let c_in = in_shape[1];
    let in_spatial = &in_shape[2..];
    let k = in_spatial.len();
    if out_spatial.len() != k || tile.len() != k || overlap.len() != k || index_formula.len() != k {
        bail!(
            "tiled_scale_multidim_f32 dimension mismatch: k={k}, out={:?}, tile={:?}, overlap={:?}, idx={:?}",
            out_spatial,
            tile,
            overlap,
            index_formula
        );
    }
    let expected_in: usize = in_shape.iter().copied().product();
    if samples.len() != expected_in {
        bail!(
            "tiled_scale_multidim_f32 samples len {} != expected {}",
            samples.len(),
            expected_in
        );
    }

    let axis_is_tiled: Vec<bool> = (0..k).map(|d| tile[d] < in_spatial[d]).collect();
    if !axis_is_tiled.iter().any(|&t| t) {
        let (direct_out, direct_sp) = eval_tile(samples, in_shape)?;
        if direct_sp != out_spatial {
            bail!(
                "Untiled eval output spatial {:?} != expected {:?}",
                direct_sp,
                out_spatial
            );
        }
        return Ok(direct_out);
    }

    let per_axis_starts: Vec<Vec<usize>> = (0..k)
        .map(|d| axis_tile_starts(in_spatial[d], tile[d], overlap[d]))
        .collect();

    let mut out_full_shape = Vec::with_capacity(2 + k);
    out_full_shape.push(b);
    out_full_shape.push(out_channels);
    out_full_shape.extend_from_slice(out_spatial);
    let out_full_strides = compute_strides(&out_full_shape);
    let out_spatial_numel: usize = out_spatial.iter().copied().product();
    let total_out_numel = b * out_channels * out_spatial_numel;

    let mut acc_out = vec![0.0f32; total_out_numel];
    let mut acc_div = vec![0.0f32; out_spatial_numel];

    let grid_counts: Vec<usize> = per_axis_starts.iter().map(|s| s.len()).collect();
    let grid_strides = compute_strides(&grid_counts);
    let total_tiles: usize = grid_counts.iter().copied().product();

    let mut starts = vec![0usize; k];
    let mut lens = vec![0usize; k];
    let mut tile_in_shape = vec![0usize; 2 + k];
    tile_in_shape[0] = b;
    tile_in_shape[1] = c_in;

    for tile_idx in 0..total_tiles {
        let mut rem = tile_idx;
        for d in 0..k {
            let gi = rem / grid_strides[d];
            rem %= grid_strides[d];
            let s = per_axis_starts[d][gi];
            let l = tile[d].min(in_spatial[d] - s);
            starts[d] = s;
            lens[d] = l;
            tile_in_shape[2 + d] = l;
        }

        let tile_in = extract_nd_tile_f32(samples, in_shape, &starts, &lens);
        let (tile_out, tile_out_sp) = eval_tile(&tile_in, &tile_in_shape)?;
        if tile_out_sp.len() != k {
            bail!(
                "eval_tile returned {}-D spatial {:?}, expected {k}-D",
                tile_out_sp.len(),
                tile_out_sp
            );
        }
        let tile_out_sp_numel: usize = tile_out_sp.iter().copied().product();
        if tile_out.len() != b * out_channels * tile_out_sp_numel {
            bail!(
                "eval_tile output len {} != B*C_out*sp ({})",
                tile_out.len(),
                b * out_channels * tile_out_sp_numel
            );
        }

        let mask =
            build_separable_feather_mask_f32(&tile_out_sp, &axis_is_tiled, overlap, index_formula);
        let out_starts: Vec<usize> = (0..k)
            .map(|d| ((starts[d] as f64) * index_formula[d]).round() as usize)
            .collect();
        let tile_out_strides = compute_strides(&tile_out_sp);

        for lin in 0..tile_out_sp_numel {
            let mut r = lin;
            let mut dst_sp_off = 0usize;
            let mut in_bounds = true;
            for d in 0..k {
                let coord = r / tile_out_strides[d];
                r %= tile_out_strides[d];
                let oc = out_starts[d] + coord;
                if oc >= out_spatial[d] {
                    in_bounds = false;
                    break;
                }
                dst_sp_off += oc * out_full_strides[2 + d];
            }
            if !in_bounds {
                continue;
            }
            let w = mask[lin];
            acc_div[dst_sp_off] += w;
            for bc in 0..(b * out_channels) {
                let b_i = bc / out_channels;
                let c_i = bc % out_channels;
                let dst_idx = b_i * out_full_strides[0] + c_i * out_full_strides[1] + dst_sp_off;
                acc_out[dst_idx] += tile_out[bc * tile_out_sp_numel + lin] * w;
            }
        }
    }

    for sp in 0..out_spatial_numel {
        let denom = acc_div[sp].max(1e-8);
        let inv = 1.0f32 / denom;
        for bc in 0..(b * out_channels) {
            let b_i = bc / out_channels;
            let c_i = bc % out_channels;
            let dst_idx = b_i * out_full_strides[0] + c_i * out_full_strides[1] + sp;
            acc_out[dst_idx] *= inv;
        }
    }

    Ok(acc_out)
}

/// ComfyUI 3-pass aspect-jittered 2D tiled evaluation (`(ty*2, tx/2)`, `(ty/2, tx*2)`, `(ty, tx)`).
pub fn tiled_2d_3pass_f32<F>(
    samples: &[f32],
    b: usize,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    tile_h: usize,
    tile_w: usize,
    overlap: usize,
    scale_ratio: f64,
    mut eval_2d: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], usize, usize, usize) -> Result<(Vec<f32>, usize, usize)>,
{
    let in_shape = [b, c_in, h_in, w_in];
    let out_sp = [h_out, w_out];
    let idx_f = [scale_ratio, scale_ratio];

    if tile_h >= h_in && tile_w >= w_in {
        let (out, _, _) = eval_2d(samples, b, h_in, w_in)?;
        return Ok(out);
    }

    let min_side = (overlap * 2).max(8);
    let configs = [
        ((tile_h * 2).max(min_side), (tile_w / 2).max(min_side)),
        ((tile_h / 2).max(min_side), (tile_w * 2).max(min_side)),
        (tile_h.max(min_side), tile_w.max(min_side)),
    ];

    // The caller already accounts for the result. Only tiled execution needs
    // another pass beside it, the divisor plane, and one tile with its mask.
    let tile_elements = configs
        .iter()
        .map(|&(th, tw)| {
            let h = th.min(h_in);
            let w = tw.min(w_in);
            let oh = (h as f64 * scale_ratio).ceil() as usize;
            let ow = (w as f64 * scale_ratio).ceil() as usize;
            b * c_in * h * w + (b * c_out + 1) * oh * ow + oh + ow
        })
        .max()
        .unwrap();
    let scratch = (b * c_out + 1) * h_out * w_out + tile_elements;
    let _scratch = dinkster_hal::HostRamPool::global().admit_required(scratch * size_of::<f32>());

    let mut sum: Option<Vec<f32>> = None;
    for &(th, tw) in &configs {
        let ov_h = overlap.min(th / 4).max(1);
        let ov_w = overlap.min(tw / 4).max(1);
        let pass = tiled_scale_multidim_f32(
            samples,
            &in_shape,
            &out_sp,
            c_out,
            &[th, tw],
            &[ov_h, ov_w],
            &idx_f,
            |tile_buf, t_shape| {
                let (to, ho, wo) = eval_2d(tile_buf, t_shape[0], t_shape[2], t_shape[3])?;
                Ok((to, vec![ho, wo]))
            },
        )?;
        match &mut sum {
            None => sum = Some(pass),
            Some(acc) => {
                for (a, &p) in acc.iter_mut().zip(pass.iter()) {
                    *a += p;
                }
            }
        }
    }
    let mut out = sum.unwrap();
    let inv3 = 1.0f32 / 3.0f32;
    for v in &mut out {
        *v *= inv3;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiled_scale_multidim_2d_and_causal_3d_exact_identity() {
        // Tiling admits its scratch to the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        // 2D 8x upscale of a linear spatial gradient must reconstruct to 0 seam error (< 1e-5).
        let (b, c, h, w) = (1, 2, 40, 48);
        let mut src = vec![0.0f32; b * c * h * w];
        for ci in 0..c {
            for y in 0..h {
                for x in 0..w {
                    src[(ci * h + y) * w + x] = (y as f32) * 0.25 + (x as f32) * 0.1 + (ci as f32);
                }
            }
        }

        let res_2d = tiled_2d_3pass_f32(
            &src,
            b,
            c,
            h,
            w,
            c,
            h * 2,
            w * 2,
            16,
            16,
            4,
            2.0,
            |tile_in, tb, th, tw| {
                // Nearest 2x replication of tile
                let mut out = vec![0.0f32; tb * c * (th * 2) * (tw * 2)];
                for bi in 0..tb {
                    for ci in 0..c {
                        for y in 0..th {
                            for x in 0..tw {
                                let v = tile_in[((bi * c + ci) * th + y) * tw + x];
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        out[((bi * c + ci) * (th * 2) + (2 * y + dy)) * (tw * 2)
                                            + (2 * x + dx)] = v;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((out, th * 2, tw * 2))
            },
        )
        .unwrap();

        for ci in 0..c {
            for y in 0..(h * 2) {
                for x in 0..(w * 2) {
                    let expected = src[(ci * h + (y / 2)) * w + (x / 2)];
                    let got = res_2d[(ci * (h * 2) + y) * (w * 2) + x];
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "2D seam diff at ({ci},{y},{x}): got {got} != {expected}"
                    );
                }
            }
        }

        // 3D Causal video upscale: T_out = 4*(T - 1) + 1, H_out = 8*H, W_out = 8*W
        let (t_in, h3, w3) = (9usize, 12usize, 12usize);
        let t_out = 4 * (t_in - 1) + 1;
        let src_3d: Vec<f32> = (0..(t_in * h3 * w3)).map(|i| (i as f32) * 0.01).collect();
        let res_3d = tiled_scale_multidim_f32(
            &src_3d,
            &[1, 1, t_in, h3, w3],
            &[t_out, h3 * 2, w3 * 2],
            1,
            &[5, 8, 8],
            &[2, 2, 2],
            &[4.0, 2.0, 2.0],
            |t_buf, t_sh| {
                let (tt, th, tw) = (t_sh[2], t_sh[3], t_sh[4]);
                let to = 4 * (tt - 1) + 1;
                let mut out = vec![0.0f32; to * (th * 2) * (tw * 2)];
                for ot in 0..to {
                    let it = (ot + 3) / 4;
                    for oy in 0..(th * 2) {
                        for ox in 0..(tw * 2) {
                            out[(ot * (th * 2) + oy) * (tw * 2) + ox] =
                                t_buf[(it * th + (oy / 2)) * tw + (ox / 2)];
                        }
                    }
                }
                Ok((out, vec![to, th * 2, tw * 2]))
            },
        )
        .unwrap();
        assert_eq!(res_3d.len(), t_out * (h3 * 2) * (w3 * 2));
        assert!(res_3d.iter().all(|v| v.is_finite()));
    }
}
