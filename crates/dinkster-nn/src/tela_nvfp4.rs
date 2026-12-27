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

#[test]
fn tela_weight_and_correction_use_the_same_input_coordinates() -> Result<()> {
    use crate::{pack_combined_linears_col_sharded, pack_linear_row_sharded, BlobBuilder};
    use dinkster_hal::ComputeBackend;
    use dinkster_safetensors::{write_raw_safetensors, RawSafetensorEntry};

    let path = std::env::temp_dir().join(format!("tela-nvfp4-{}.safetensors", std::process::id()));
    let mut weight = vec![0u8; 128 * 64];
    let mut scales = vec![0x38; 128 * 8];
    let mut smooth = vec![bf16::ONE; 128];
    let mut down = vec![bf16::ZERO; 32 * 128];
    let mut up = vec![bf16::ZERO; 128 * 32];
    // Output 97, input 82: E2M1 (3, -1), E4M3 scale 2, global scale 0.5.
    weight[97 * 64 + 41] = 0xa5;
    scales[97 * 8 + 5] = 0x40;
    smooth[82] = bf16::from_f32(4.);
    down[7 * 128 + 82] = bf16::from_f32(6.);
    up[97 * 32 + 7] = bf16::from_f32(2.);
    write_raw_safetensors(
        &path,
        &[
            ("format", "nvfp4"),
            ("self_contained", "true"),
            ("cache_tag", "h3_nvfp4_hsvd_r32_v3"),
            ("block_size", "16"),
            ("hadamard", "none"),
        ],
        &[
            RawSafetensorEntry {
                name: "p.weight",
                dtype: "U8",
                shape: &[128, 64],
                data: &weight,
            },
            RawSafetensorEntry {
                name: "p.weight_scale",
                dtype: "F8_E4M3",
                shape: &[128, 8],
                data: &scales,
            },
            RawSafetensorEntry {
                name: "p.weight_scale_2",
                dtype: "F32",
                shape: &[],
                data: &0.5f32.to_le_bytes(),
            },
            RawSafetensorEntry {
                name: "p.smooth_scale",
                dtype: "BF16",
                shape: &[128],
                data: bytemuck::cast_slice(&smooth),
            },
            RawSafetensorEntry {
                name: "p.lora_down",
                dtype: "BF16",
                shape: &[32, 128],
                data: bytemuck::cast_slice(&down),
            },
            RawSafetensorEntry {
                name: "p.lora_up",
                dtype: "BF16",
                shape: &[128, 32],
                data: bytemuck::cast_slice(&up),
            },
        ],
    )?;
    let st = SafetensorsFile::open(&path)?;
    // A hooked projection receives its activation in the same scratch it smooths.
    // The adapter contributes 2, the weight 0.75 and the correction 3, not 0.75.
    let _device = dinkster_hal::device_test_guard();
    if crate::CudaBackend::device_count() != 0 {
        let be = crate::CudaBackend::new(2 << 30)?;
        if be.kind() == dinkster_hal::BackendKind::Cuda {
            use crate::{exec_linear, EpilogueMode, InputAct, LinearScratch};
            let mut blob = BlobBuilder::with_capacity(0);
            let mut spec = pack_linear_row_sharded(&st, "p", 0, 1, DType::BF16, &mut blob)?;
            let weights = blob.finish_vec();
            let q = weights.len().next_multiple_of(256);
            let input = q + 512;
            let output = input + 512;
            let temp = output + 512;
            let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, temp + (32 << 20))?;
            let stream = be.compute_stream();
            ws.upload_slice(0, &weights, stream)?;
            let scratch = LinearScratch {
                q_act_i8: ws.ptr_offset(q).cast(),
                row_scales: ws.ptr_offset(q + 256).cast(),
                c_i32: ws.ptr_offset(temp).cast(),
                act_buf: ws.ptr_offset(input),
            };
            let out = ws.ptr_offset(output);
            let mut x = [bf16::ZERO; 256];
            x[82] = bf16::ONE;
            for fallback in [true, false] {
                if let LinearEncoding::NvFp4 {
                    full_precision_mm, ..
                } = &mut spec.encoding
                {
                    *full_precision_mm = fallback;
                }
                ws.upload_slice(input, &x, stream)?;
                ws.upload_slice(output, &[bf16::from_f32(2.); 256], stream)?;
                unsafe {
                    exec_linear(
                        &be,
                        &spec,
                        ws.ptr_offset(0),
                        scratch.act_buf,
                        2,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.,
                        EpilogueMode::AddBeforeRound,
                        out,
                        std::ptr::null(),
                        std::ptr::null(),
                        out,
                        &scratch,
                    )?;
                }
                be.sync_compute()?;
                let y = ws.download_vec::<bf16>(output, 256)?;
                assert_eq!(y[97].to_f32(), 5.75);
                assert_eq!(y[225].to_f32(), 2.);
            }
        }
    }
    for (world, rank, column) in [(1, 0, false), (2, 1, false), (2, 1, true)] {
        let mut b = BlobBuilder::with_capacity(0);
        let spec = if column {
            pack_combined_linears_col_sharded(&st, &["p"], rank, world, DType::BF16, &mut b)?
        } else {
            pack_linear_row_sharded(&st, "p", rank, world, DType::BF16, &mut b)?
        };
        let LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            svd: Some(svd),
            ..
        } = spec.encoding
        else {
            panic!("lost NVFP4 correction")
        };
        let (r, c) = (97 % spec.out_features, 82 % spec.in_features);
        let data = b.finish_vec();
        let read = |off| bf16::from_le_bytes([data[off], data[off + 1]]).to_f32();
        let index = r * spec.in_features + c;
        assert_eq!(data[w_fp4_off + index / 2], 0xa5);
        assert_eq!(data[sfb_ue4m3_off + index / 16], 0x40);
        let s = w_scale2_f32_off + 4 * r;
        let global = f32::from_le_bytes(data[s..s + 4].try_into()?);
        let main = 3. * 2. * global / read(svd.smooth_off.unwrap() + 2 * c);
        let correction = read(svd.down_bf16_off + 2 * (7 * spec.in_features + c))
            * read(svd.up_bf16_off + 2 * (r * svd.rank + 7));
        assert_eq!(main + correction, 3.75);
    }
    drop(st);
    std::fs::remove_file(path)?;
    Ok(())
}
