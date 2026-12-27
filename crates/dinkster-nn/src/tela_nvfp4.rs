use super::{bf16, BlobSink, DType, LinearEncoding, LinearSpec, SafetensorsFile, SvdResidualSpec};
use anyhow::{ensure, Result};
use std::ops::Range;

pub(super) fn matches(st: &SafetensorsFile) -> bool {
    st.metadata_str("format") == Some("nvfp4")
        && st.metadata_str("self_contained") == Some("true")
        && st
            .metadata_str("cache_tag")
            .is_some_and(|s| s.contains("_nvfp4_"))
}

// Tela stores hardware-order E2M1 pairs and row-major block scales. Keep whole
// rows file-backed, including when a rank is assigned only part of the output.
pub(super) fn pack(
    st: &SafetensorsFile,
    prefix: &str,
    rows: Range<usize>,
    cols: Range<usize>,
    dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let (n, k) = st.linear_logical_shape(prefix)?;
    ensure!(
        st.metadata_str("block_size") == Some("16") && st.metadata_str("hadamard") == Some("none"),
        "Unsupported Tela NVFP4 block size or Hadamard transform at {prefix}"
    );
    ensure!(dtype == DType::BF16 && cols.len() % 64 == 0 && !cols.is_empty() && !rows.is_empty(),
        "Tela NVFP4 needs BF16 activations and a nonempty multiple of 64 input channels at {prefix}");
    let tensor = |suffix: &str, dt: DType, shape: &[usize]| -> Result<&[u8]> {
        let key = format!("{prefix}.{suffix}");
        let meta = st.meta(&key)?;
        let bytes = st.bytes(&key)?;
        ensure!(
            meta.dtype == dt
                && meta.shape == shape
                && shape
                    .iter()
                    .try_fold(dt.byte_size(), |s, d| s.checked_mul(*d))
                    == Some(bytes.len()),
            "Invalid Tela NVFP4 tensor {key}, expected {dt:?} {shape:?}"
        );
        Ok(bytes)
    };
    let mut matrix = |suffix, dt, block| -> Result<usize> {
        let stride = k / block;
        let raw = tensor(suffix, dt, &[n, stride])?;
        let raw = &raw[rows.start * stride..rows.end * stride];
        if cols.len() == k {
            return Ok(builder.push_aligned(raw));
        }
        let width = cols.len() / block;
        builder.push_filled(rows.len() * width, |dst| {
            for (out, src) in dst.chunks_exact_mut(width).zip(raw.chunks_exact(stride)) {
                out.copy_from_slice(&src[cols.start / block..cols.end / block]);
            }
            Ok(())
        })
    };
    let w_fp4_off = matrix("weight", DType::U8, 2)?;
    let sfb_ue4m3_off = matrix("weight_scale", DType::F8E4M3, 16)?;
    let key = format!("{prefix}.weight_scale_2");
    let shape = &st.meta(&key)?.shape;
    ensure!(
        shape.is_empty() || shape == &[1],
        "Expected one global scale at {prefix}"
    );
    let scale = f32::from_le_bytes(tensor("weight_scale_2", DType::F32, shape)?.try_into()?);
    ensure!(
        scale.is_finite() && scale > 0.,
        "Invalid global scale at {prefix}"
    );
    let w_scale2_f32_off = builder.push_pod(&vec![scale; rows.len()]);

    // The main kernel divides its input by smooth_scale, but passes the original
    // activation to the correction GEMM. Fold the same divisor into down once.
    let smooth = tensor("smooth_scale", DType::BF16, &[k])?;
    let smooth = &smooth[2 * cols.start..2 * cols.end];
    let smooth_off = builder.push_aligned(smooth);
    let rank = 32;
    let down = tensor("lora_down", DType::BF16, &[rank, k])?;
    let up = tensor("lora_up", DType::BF16, &[n, rank])?;
    let down_bf16_off = builder.push_filled(rank * cols.len() * 2, |dst| {
        let divisors = super::bf16_vec_from_le_bytes(smooth);
        ensure!(
            divisors.iter().all(|v| v.is_finite() && v.to_f32() > 0.),
            "Invalid smoothing at {prefix}"
        );
        for (out, src) in dst
            .chunks_exact_mut(cols.len() * 2)
            .zip(down.chunks_exact(k * 2))
        {
            let src = &src[cols.start * 2..cols.end * 2];
            for ((d, s), divisor) in out
                .chunks_exact_mut(2)
                .zip(src.chunks_exact(2))
                .zip(&divisors)
            {
                let v = bf16::from_le_bytes([s[0], s[1]]).to_f32() / divisor.to_f32();
                d.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        Ok(())
    })?;
    let up_bf16_off = builder.push_aligned(&up[rows.start * rank * 2..rows.end * rank * 2]);
    let (bias_f32_off, bias_out_off) = if cols.start == 0 && st.contains(&format!("{prefix}.bias"))
    {
        let bias = st.read_f32_vec(&format!("{prefix}.bias"))?;
        ensure!(bias.len() == n, "Invalid bias at {prefix}");
        let values = &bias[rows.clone()];
        (
            Some(builder.push_pod(values)),
            Some(
                builder.push_pod(
                    &values
                        .iter()
                        .copied()
                        .map(bf16::from_f32)
                        .collect::<Vec<_>>(),
                ),
            ),
        )
    } else {
        (None, None)
    };
    Ok(LinearSpec {
        out_features: rows.len(),
        in_features: cols.len(),
        encoding: LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            pre_quant_scale_off: None,
            bias_f32_off,
            bias_out_off,
            full_precision_mm: false,
            svd: Some(SvdResidualSpec {
                rank,
                down_bf16_off,
                up_bf16_off,
                smooth_off: Some(smooth_off),
            }),
        },
    })
}
