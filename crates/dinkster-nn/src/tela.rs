use super::*;
use anyhow::Context;
use std::ops::Range;

// The shared dequantization tile holds codes, one half per group and the BF16
// correction intermediate. It does not alias the caller's input activation buffer.
pub(super) fn tile_rows(k: usize, group: usize, rank: usize) -> Result<usize> {
    let rows = (32 << 20) / (k + 2 * (k / group + rank));
    if rows == 0 {
        bail!("Tela input row exceeds the dequantization tile");
    }
    Ok(rows.min(65535 * 16))
}

pub(super) fn pack(
    st: &SafetensorsFile,
    prefix: &str,
    rows: &[Range<usize>],
    cols: Range<usize>,
    adapter: Option<(&LoraPair<'_>, f32)>,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let QuantSpec::TelaW4A8 { group_size, rank } = st.module_quant_spec(prefix)? else {
        bail!("Expected a Tela W4A8 projection at {prefix}");
    };
    let (n, k) = (rows.iter().map(Range::len).sum::<usize>(), cols.len());
    let width = st.meta(&format!("{prefix}.smooth_scale"))?.shape[0];
    if cols.start % group_size != 0 || k % group_size != 0 {
        bail!("Tela shard at {prefix} splits a Walsh group of {group_size} inputs");
    }
    let bytes = |suffix: &str| st.bytes(&format!("{prefix}.{suffix}"));
    let mut matrix = |suffix: &str, divisor: usize| -> Result<usize> {
        let src = bytes(suffix)?;
        let stride = width / divisor;
        if k == width {
            let pieces: Vec<_> = rows
                .iter()
                .map(|r| &src[r.start * stride..r.end * stride])
                .collect();
            return Ok(builder.push_joined(n * stride, &pieces));
        }
        let [r] = rows else {
            bail!("Cannot split both dimensions of {prefix}")
        };
        let src = &src[r.start * stride..r.end * stride];
        builder.push_filled(n * (k / divisor), |dst| {
            for (from, to) in src
                .chunks_exact(stride)
                .zip(dst.chunks_exact_mut(k / divisor))
            {
                to.copy_from_slice(&from[cols.start / divisor..cols.end / divisor]);
            }
            Ok(())
        })
    };
    let w_q4_off = matrix("q_weight", 2)?;
    let scales_off = matrix("w_scale", group_size / 2)?;
    let smooth = &bytes("smooth_scale")?[cols.start * 2..cols.end * 2];
    let smooth_off = Some(builder.push_aligned(smooth));
    let up = bytes("lora_up")?;
    let up_bf16_off = if let Some((pair, _)) = adapter {
        if pair.in_features != k || pair.out_features != n {
            bail!("Incompatible Tela adapter at {prefix}");
        }
        // Append the user's branch without smoothing it or requantizing the base.
        let stride = rank + pair.rank;
        builder.push_filled(n * stride * 2, |dst| {
            for (base, row) in up.chunks_exact(rank * 2).zip(dst.chunks_exact_mut(stride * 2)) {
                row[..rank * 2].copy_from_slice(base);
            }
            pair.write_bf16_b_strided_into(bytemuck::cast_slice_mut(dst), stride, rank)
        })?
    } else {
        let pieces: Vec<_> = rows
            .iter()
            .map(|r| &up[r.start * rank * 2..r.end * rank * 2])
            .collect();
        builder.push_joined(n * rank * 2, &pieces)
    };
    let total_rank = rank + adapter.map_or(0, |(pair, _)| pair.rank);
    // Capacity probes and windows outside the correction need no factor reads.
    let down_bf16_off = builder.push_filled(total_rank * k * 2, |dst| {
        let smooth = bf16_vec_from_le_bytes(smooth);
        if smooth.iter().any(|x| !x.is_finite() || x.to_f32() <= 0.0) {
            bail!("Invalid Tela smoothing factor at {prefix}");
        }
        let (base, extra) = dst.split_at_mut(rank * k * 2);
        let mut down = base.chunks_exact_mut(2);
        // The correction consumes the original activation. Fold inverse smoothing
        // into the checkpoint down matrix before the BF16 rounding used by Tela.
        for row in bytes("lora_down")?.chunks_exact(width * 2) {
            for (v, s) in row[cols.start * 2..cols.end * 2]
                .chunks_exact(2)
                .zip(&smooth)
            {
                let d = bf16::from_le_bytes([v[0], v[1]]);
                down.next()
                    .unwrap()
                    .copy_from_slice(&bf16::from_f32(d.to_f32() / s.to_f32()).to_le_bytes());
            }
        }
        if let Some((pair, strength)) = adapter {
            let a = bytemuck::cast_slice_mut::<_, bf16>(extra);
            pair.write_bf16_a_alpha_folded_into(false, a)?;
            for v in a {
                *v = bf16::from_f32(v.to_f32() * strength);
            }
        }
        Ok(())
    })?;
    let bias = format!("{prefix}.bias");
    let bias_off = if cols.start == 0 && st.contains(&bias) {
        let values = st.read_f32_vec(&bias)?;
        let pieces = rows
            .iter()
            .map(|r| {
                values
                    .get(r.clone())
                    .map(bytemuck::cast_slice)
                    .context("Invalid Tela bias length")
            })
            .collect::<Result<Vec<_>>>()?;
        Some(builder.push_joined(n * 4, &pieces))
    } else {
        None
    };
    Ok(LinearSpec {
        in_features: k,
        out_features: n,
        encoding: LinearEncoding::TelaW4A8 {
            group_size,
            w_q4_off,
            scales_off,
            bias_off,
            svd: SvdResidualSpec {
                rank: total_rank,
                down_bf16_off,
                up_bf16_off,
                smooth_off,
            },
        },
    })
}
