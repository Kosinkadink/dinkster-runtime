use super::*;
use dinkster_safetensors::SafetensorsFile;

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn write_safetensors(path: &std::path::Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut hdr = String::from("{");
    let mut off = 0usize;
    for (idx, (name, dt, shape, raw)) in entries.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let end = off + raw.len();
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            shape_s.join(",")
        ));
        off = end;
    }
    hdr.push('}');
    let mut hdr_bytes = hdr.into_bytes();
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + off);
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    for (_, _, _, raw) in entries {
        file_bytes.extend_from_slice(raw);
    }
    std::fs::write(path, file_bytes).unwrap();
}

fn write_gguf_v3(path: &std::path::Path, tensors: &[(&str, u32, &[u64], &[u8])]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0

    let mut data_blob = Vec::new();
    for (name, ggml_type, ne_gguf, raw) in tensors {
        while data_blob.len() % 32 != 0 {
            data_blob.push(0);
        }
        let rel_off = data_blob.len() as u64;
        data_blob.extend_from_slice(raw);

        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(ne_gguf.len() as u32).to_le_bytes());
        for &d in *ne_gguf {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ggml_type.to_le_bytes());
        out.extend_from_slice(&rel_off.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&data_blob);
    std::fs::write(path, out).unwrap();
}

fn run_spec_m(
    be: &Arc<CudaBackend>,
    spec: &LinearSpec,
    weights_vmm: &VmmAllocation,
    x_bf16: &[bf16],
    m: usize,
    k: usize,
) -> Vec<f32> {
    let n = spec.out_features;
    let x_vmm = VmmAllocation::alloc(be, (m * k * 2).max(256)).unwrap();
    let y_vmm = VmmAllocation::alloc(be, (m * n * 2).max(256)).unwrap();
    let ws_vmm = VmmAllocation::alloc(be, 64 << 20).unwrap();
    x_vmm
        .copy_from_host_async(0, bytemuck::cast_slice(x_bf16), be.compute_stream())
        .unwrap();
    let ws_base = ws_vmm.as_ptr() as *mut u8;
    let scratch = unsafe {
        LinearScratch {
            q_act_i8: ws_base as *mut i8,
            row_scales: ws_base.add(1 << 20) as *mut f32,
            c_i32: ws_base.add(2 << 20) as *mut i32,
            act_buf: ws_base.add(50 << 20) as *mut c_void,
        }
    };
    prewarm_linear(be, spec, m).unwrap();
    unsafe {
        exec_linear(
            be,
            spec,
            weights_vmm.as_ptr(),
            x_vmm.as_ptr(),
            m,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            y_vmm.ptr_offset(0),
            &scratch,
        )
        .unwrap();
    }
    be.sync_compute().unwrap();
    let y_bf16 = y_vmm.download_vec::<bf16>(0, m * n).unwrap();
    y_bf16.into_iter().map(|v| v.to_f32()).collect()
}

#[test]
fn int8_adapter_scales_match_when_packed_separately() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let path = std::env::temp_dir().join(format!("dk_i8_adapter_{}.safetensors", std::process::id()));
    let cfg = br#"{"format":"int8_tensorwise","convrot":true}"#;
    write_safetensors(&path, &[
        ("p.weight", "I8", &[64, 256], &[0; 64 * 256]),
        ("p.weight_scale", "F32", &[1], &1f32.to_le_bytes()),
        ("p.comfy_quant", "U8", &[cfg.len()], cfg),
        ("p.lora_A.weight", "BF16", &[8, 256], bytemuck::cast_slice(&[bf16::ONE; 8 * 256])),
        ("p.lora_B.weight", "BF16", &[64, 8], bytemuck::cast_slice(&[bf16::ONE; 64 * 8])),
    ]);
    let st = SafetensorsFile::open(&path).unwrap();
    let adapter = LoraArchive::open(&path, 0.25).unwrap();
    let merger = GpuLoraMerger::new(&be, 1 << 20).unwrap();
    let lora = Some((&adapter, &merger));
    let mut measure = WindowBlobSink::measure();
    pack_linear(&st, "p", DType::BF16, lora, &mut measure).unwrap();
    let mut builder = BlobBuilder::with_capacity(measure.next_offset());
    pack_linear(&st, "p", DType::BF16, lora, &mut builder).unwrap();
    let blob = builder.finish_vec();
    assert_eq!(measure.next_offset(), blob.len());
    let mut scales = [0; 64 * 4];
    let mut window = WindowBlobSink::new(&mut scales, 64 * 256);
    pack_linear(&st, "p", DType::BF16, lora, &mut window).unwrap();
    assert_eq!(scales, blob[64 * 256..]);
    assert!(scales.chunks_exact(4).all(|s| f32::from_le_bytes(s.try_into().unwrap()) > 0.));
    drop((st, adapter));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn tela_signed_groups_and_checkpoint_correction_survive_an_adapter() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let path = std::env::temp_dir().join(format!("dk_tela_{}.safetensors", std::process::id()));
    let mut codes = [0u8; 128];
    codes[0] = 0x87;
    codes[32] = 0xe3;
    let scales = [0.5, 2., 1., 1.].map(half::f16::from_f32);
    let mut smooth = [bf16::ONE; 128];
    smooth[0] = bf16::from_f32(2.);
    smooth[65] = bf16::from_f32(4.);
    let mut down = [bf16::ZERO; 8 * 128];
    down[0] = bf16::from_f32(0.5);
    let mut up = [bf16::ZERO; 16];
    up[0] = bf16::from_f32(2.);
    up[8] = bf16::from_f32(-1.);
    let mut a = [bf16::ZERO; 128];
    a[65] = bf16::ONE;
    write_safetensors(&path, &[
        ("p.q_weight", "U8", &[2, 64], &codes),
        ("p.w_scale", "F16", &[2, 2], bytemuck::cast_slice(&scales)),
        ("p.smooth_scale", "BF16", &[128], bytemuck::cast_slice(&smooth)),
        ("p.lora_down", "BF16", &[8, 128], bytemuck::cast_slice(&down)),
        ("p.lora_up", "BF16", &[2, 8], bytemuck::cast_slice(&up)),
        ("p.bias", "F32", &[2], bytemuck::cast_slice(&[1f32, 2.])),
        ("p.lora_A.weight", "BF16", &[1, 128], bytemuck::cast_slice(&a)),
        ("p.lora_B.weight", "F32", &[2, 1], bytemuck::cast_slice(&[1f32, -2.])),
    ]);
    let st = SafetensorsFile::open(&path).unwrap();
    let adapter = LoraArchive::open(&path, 0.25).unwrap();
    let merger = GpuLoraMerger::new(&be, 1 << 20).unwrap();
    let mut x = [bf16::ZERO; 128];
    x[0] = bf16::from_f32(16.);
    x[65] = bf16::from_f32(32.);
    // The two Walsh impulses give (7 - 8) / 2 + (3 + 2) * 2. The correction
    // adds [8, -4] before bias. The adapter uses the unsmoothed second impulse.
    for (lora, expected) in [(None, [18.5, -2.]), (Some((&adapter, &merger)), [26.5, -18.])] {
        let mut builder = BlobBuilder::with_capacity(0);
        let spec = pack_linear(&st, "p", DType::BF16, lora, &mut builder).unwrap();
        let blob = builder.finish_vec();
        let mut measure = WindowBlobSink::measure();
        pack_linear(&st, "p", DType::BF16, lora, &mut measure).unwrap();
        assert_eq!(measure.next_offset(), blob.len());
        let mut exact = vec![0; measure.next_offset()];
        let mut writer = SliceBlobWriter::new(&mut exact);
        pack_linear(&st, "p", DType::BF16, lora, &mut writer).unwrap();
        drop(writer);
        assert_eq!(exact, blob);
        let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
        weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
        assert_eq!(run_spec_m(&be, &spec, &weights, &x, 1, 128), expected);
    }
    for rank in 0..2 {
        let mut builder = BlobBuilder::with_capacity(0);
        let spec = pack_linear_row_sharded(&st, "p", rank, 2, DType::BF16, &mut builder).unwrap();
        let blob = builder.finish_vec();
        let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
        weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
        let input = &x[rank * 64..(rank + 1) * 64];
        // Only the first shard contributes the bias and the nonzero down column.
        assert_eq!(run_spec_m(&be, &spec, &weights, input, 1, 64), [[8.5, -2.], [10., 0.]][rank]);

        let mut builder = BlobBuilder::with_capacity(0);
        let spec = pack_combined_linears_col_sharded(&st, &["p"], rank, 2, DType::BF16, &mut builder).unwrap();
        let blob = builder.finish_vec();
        let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
        weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
        assert_eq!(run_spec_m(&be, &spec, &weights, &x, 1, 128), [[18.5], [-2.]][rank]);
    }
    drop((st, adapter));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn tela_batched_projection_matches_short_batches_across_partial_rows() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let path = std::env::temp_dir().join(format!("dk_tela_batch_{}.safetensors", std::process::id()));
    let (m, n, k) = (67, 128, 512);
    let codes: Vec<_> = (0..n * k / 2).map(|i| (i * 37 + i / 97) as u8).collect();
    let scales: Vec<_> = (0..n * 2).map(|i| half::f16::from_f32((i % 7 + 1) as f32 / 32.)).collect();
    let mut down = vec![bf16::ZERO; 16 * k];
    down[k - 1] = bf16::ONE;
    write_safetensors(&path, &[
        ("p.q_weight", "U8", &[n, k / 2], &codes),
        ("p.w_scale", "F16", &[n, 2], bytemuck::cast_slice(&scales)),
        ("p.smooth_scale", "BF16", &[k], bytemuck::cast_slice(&vec![bf16::ONE; k])),
        ("p.lora_down", "BF16", &[16, k], bytemuck::cast_slice(&down)),
        ("p.lora_up", "BF16", &[n, 16], bytemuck::cast_slice(&vec![bf16::ONE; n * 16])),
    ]);
    let st = SafetensorsFile::open(&path).unwrap();
    let mut builder = BlobBuilder::with_capacity(0);
    let spec = pack_linear(&st, "p", DType::BF16, None, &mut builder).unwrap();
    let blob = builder.finish_vec();
    let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
    weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
    let x: Vec<_> = (0..m * k).map(|i| bf16::from_f32((i * 13 % 101) as f32 - 50.)).collect();
    let expected: Vec<_> = x.chunks(17 * k)
        .flat_map(|rows| run_spec_m(&be, &spec, &weights, rows, rows.len() / k, k))
        .collect();
    assert_eq!(run_spec_m(&be, &spec, &weights, &x, m, k), expected);
    drop(st);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn tela_fused_shards_take_their_own_queries_keys_and_values() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let path = std::env::temp_dir().join(format!("dk_fused_{}.safetensors", std::process::id()));
    let mut codes = [0u8; 8 * 32];
    let mut up = [bf16::ZERO; 8 * 8];
    let mut down = [bf16::ZERO; 8 * 64];
    down[0] = bf16::ONE;
    for i in 0..8 {
        codes[i * 32] = i as u8;
        up[i * 8] = bf16::from_f32(i as f32);
    }
    let scales = [1., 2., 3., 4., 5., 6., 7., 8.].map(half::f16::from_f32);
    let mut dense = [bf16::ZERO; 8 * 64];
    for i in 0..8 {
        dense[i * 64] = bf16::from_f32(i as f32 + 1.);
    }
    let mx = br#"{"format":"mxfp8"}"#;
    write_safetensors(&path, &[
        ("a.qkv.q_weight", "U8", &[8, 32], &codes),
        ("a.qkv.w_scale", "F16", &[8, 1], bytemuck::cast_slice(&scales)),
        ("a.qkv.smooth_scale", "BF16", &[64], bytemuck::cast_slice(&[bf16::ONE; 64])),
        ("a.qkv.lora_down", "BF16", &[8, 64], bytemuck::cast_slice(&down)),
        ("a.qkv.lora_up", "BF16", &[8, 8], bytemuck::cast_slice(&up)),
        ("a.o.weight", "BF16", &[64, 4], &[0; 512]),
        ("b.qkv.weight", "BF16", &[8, 64], bytemuck::cast_slice(&dense)),
        ("b.o.weight", "BF16", &[64, 4], &[0; 512]),
        ("mx.weight", "F8_E4M3", &[128, 64], &[0x38; 128 * 64]),
        ("mx.weight_scale", "U8", &[128, 4], &[128; 512]),
        ("mx.comfy_quant", "U8", &[mx.len()], mx),
    ]);
    let st = SafetensorsFile::open(&path).unwrap();
    let group = ProjectionGroup::resolve(&st, "a", "qkv", &["q", "k", "v"], "o", 64).unwrap();
    let mut x = [bf16::ZERO; 64];
    x[0] = bf16::from_f32(8.);
    // Channel i contributes i*(i+1) from the Walsh impulse and 8*i from the correction.
    for (rank, expected) in [[0., 10., 52., 90.], [22., 36., 70., 112.]].into_iter().enumerate() {
        let mut builder = BlobBuilder::with_capacity(0);
        let spec = group.pack(&st, DType::BF16, TpShardConfig::new(rank, 2).unwrap(), &mut builder).unwrap();
        let blob = builder.finish_vec();
        assert_eq!(blob.len(), group.estimated_bytes(&st, DType::BF16, 2).unwrap());
        let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
        weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
        assert_eq!(run_spec_m(&be, &spec, &weights, &x, 1, 64), expected);
    }
    let dense_group = ProjectionGroup::resolve(&st, "b", "qkv", &["q", "k", "v"], "o", 64).unwrap();
    let tp = TpShardConfig::new(1, 2).unwrap();
    let mut b = BlobBuilder::with_capacity(0);
    let fused = dense_group.pack(&st, DType::BF16, tp, &mut b).unwrap();
    let mixed = pack_combined_linears_col_sharded(&st, &["a.qkv", "b.qkv"], 1, 2, DType::BF16, &mut b).unwrap();
    // A dense conversion would turn the MXFP8 weight 1 * 2 into 1.
    assert!(pack_combined_linears_col_sharded(&st, &["a.qkv", "mx"], 1, 2, DType::BF16, &mut b).is_err());
    let blob = b.finish_vec();
    let weights = VmmAllocation::alloc(&be, blob.len()).unwrap();
    weights.copy_from_host_async(0, &blob, be.compute_stream()).unwrap();
    assert_eq!(run_spec_m(&be, &fused, &weights, &x, 1, 64), [24., 32., 48., 64.]);
    assert_eq!(run_spec_m(&be, &mixed, &weights, &x, 1, 64), [52., 70., 90., 112., 40., 48., 56., 64.]);
    drop(st);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn test_mxfp8_fp8svd_gguf_and_mixed_siblings_gpu_parity() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let dir = std::env::temp_dir().join(format!("dk_nn_seams_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. MXFP8 (N=128, K=256) + FP8+SVD (.scale_weight + .svd_up + .svd_down)
    let (n, k, r) = (128usize, 256usize, 8usize);
    // Use exact FP8 E4M3 encodings: 0x38 = 1.0, 0x30 = 0.5, 0xB8 = -1.0, 0x40 = 2.0
    let fp8_lut: [(u8, f32); 4] = [(0x38, 1.0), (0x30, 0.5), (0xB8, -1.0), (0x40, 2.0)];
    let mut w_fp8 = vec![0u8; n * k];
    let mut w_f32_unscaled = vec![0.0f32; n * k];
    for i in 0..(n * k) {
        let (code, val) = fp8_lut[(i * 7 + 3) & 3];
        w_fp8[i] = code;
        w_f32_unscaled[i] = val;
    }
    // Unswizzled E8M0 scales [128, 8] -> swizzle into SWIZZLE_32_4_4 [128, 8]
    let kb = k / 32; // 8
    let mut e8m0_unswiz = vec![127u8; n * kb];
    for row in 0..n {
        for col in 0..kb {
            // exponents 125..=129 -> 0.25 .. 4.0
            e8m0_unswiz[row * kb + col] = 125 + ((row + col) % 5) as u8;
        }
    }
    // Inverse of unswizzle_nvfp4_block_scales for 128 x 8 (1 row tile of 128, 2 col tiles of 4)
    let mut e8m0_swiz = vec![0u8; 128 * 8];
    for r32 in 0..4 {
        for r_in in 0..32 {
            let dst_r = r32 * 32 + r_in;
            for ct in 0..2 {
                for c_in in 0..4 {
                    let dst_c = ct * 4 + c_in;
                    let flat = (ct * 512) + r_in * 16 + r32 * 4 + c_in;
                    e8m0_swiz[flat] = e8m0_unswiz[dst_r * kb + dst_c];
                }
            }
        }
    }
    let mxfp8_qjson = br#"{"format":"mxfp8"}"#;
    let svd_up_bf: Vec<bf16> = (0..(n * r))
        .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.05))
        .collect();
    let svd_dn_bf: Vec<bf16> = (0..(r * k))
        .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05))
        .collect();
    let fp8_scale = [0.25f32];

    let st_path = dir.join("mxfp8_and_svd.safetensors");
    write_safetensors(
        &st_path,
        &[
            ("mx.weight", "F8_E4M3", &[n, k], &w_fp8),
            ("mx.weight_scale", "U8", &[128, 8], &e8m0_swiz),
            ("mx.comfy_quant", "U8", &[mxfp8_qjson.len()], mxfp8_qjson),
            ("fp8svd.weight", "F8_E4M3", &[n, k], &w_fp8),
            (
                "fp8svd.scale_weight",
                "F32",
                &[1],
                bytemuck::cast_slice(&fp8_scale),
            ),
            (
                "fp8svd.svd_up",
                "BF16",
                &[n, r],
                bytemuck::cast_slice(&svd_up_bf),
            ),
            (
                "fp8svd.svd_down",
                "BF16",
                &[r, k],
                bytemuck::cast_slice(&svd_dn_bf),
            ),
        ],
    );

    let st = SafetensorsFile::open(&st_path).unwrap();
    let mut builder = BlobBuilder::with_capacity(0);
    let mx_spec = pack_linear(&st, "mx", DType::BF16, None, &mut builder).unwrap();
    let svd_spec = pack_linear(&st, "fp8svd", DType::BF16, None, &mut builder).unwrap();
    assert!(matches!(mx_spec.encoding, LinearEncoding::MxFp8 { .. }));
    assert!(matches!(
        svd_spec.encoding,
        LinearEncoding::Fp8E4M3 { svd: Some(_), .. }
    ));
    let blob = builder.finish_vec();
    let vmm = VmmAllocation::alloc(&be, blob.len().max(256)).unwrap();
    vmm.copy_from_host_async(0, &blob, be.compute_stream())
        .unwrap();
    be.sync_compute().unwrap();

    for &m in &[1usize, 16usize, 32usize] {
        let x_bf: Vec<bf16> = (0..(m * k))
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.125))
            .collect();
        let y_mx = run_spec_m(&be, &mx_spec, &vmm, &x_bf, m, k);
        let mut ref_mx = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let e = e8m0_unswiz[ni * kb + (ki / 32)];
                    let sc = f32::from_bits((e as u32) << 23);
                    acc += x_bf[mi * k + ki].to_f32() * (w_f32_unscaled[ni * k + ki] * sc);
                }
                ref_mx[mi * n + ni] = acc;
            }
        }
        assert!(
            cos_sim(&y_mx, &ref_mx) > 0.9999,
            "MXFP8 M={m} cos={}",
            cos_sim(&y_mx, &ref_mx)
        );

        let y_svd = run_spec_m(&be, &svd_spec, &vmm, &x_bf, m, k);
        let mut ref_svd = vec![0.0f32; m * n];
        for mi in 0..m {
            let mut mid = vec![0.0f32; r];
            for ri in 0..r {
                let mut s = 0.0f32;
                for ki in 0..k {
                    s += x_bf[mi * k + ki].to_f32() * svd_dn_bf[ri * k + ki].to_f32();
                }
                mid[ri] = s;
            }
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x_bf[mi * k + ki].to_f32() * (w_f32_unscaled[ni * k + ki] * 0.25);
                }
                for ri in 0..r {
                    acc += mid[ri] * svd_up_bf[ni * r + ri].to_f32();
                }
                ref_svd[mi * n + ni] = acc;
            }
        }
        assert!(
            cos_sim(&y_svd, &ref_svd) > 0.9999,
            "FP8+SVD M={m} cos={}",
            cos_sim(&y_svd, &ref_svd)
        );
    }

    // 2. GGUF v3 Q8_0 + Q4_0 + BF16 combined via MixedSiblings (`pack_combined_linears`)
    let n_sub = 64usize;
    let k_gg = 256usize;
    // Build Q8_0 [n_sub, k_gg]: 34 bytes per 32-elem block (f16 scale + 32 i8)
    let n_blk32 = (n_sub * k_gg) / 32;
    let mut q8_raw = Vec::with_capacity(n_blk32 * 34);
    let mut q8_ref_w = vec![0.0f32; n_sub * k_gg];
    for b_idx in 0..n_blk32 {
        let d_f16 = half::f16::from_f32(0.03125);
        q8_raw.extend_from_slice(&d_f16.to_bits().to_le_bytes());
        for j in 0..32 {
            let q = (((b_idx * 13 + j * 5) % 61) as i32 - 30) as i8;
            q8_raw.push(q as u8);
            q8_ref_w[b_idx * 32 + j] = d_f16.to_f32() * (q as f32);
        }
    }
    // Build Q4_0 [n_sub, k_gg]: 18 bytes per 32-elem block (f16 scale + 16 packed nibbles, low=0..15, high=16..31, offset -8)
    let mut q4_raw = Vec::with_capacity(n_blk32 * 18);
    let mut q4_ref_w = vec![0.0f32; n_sub * k_gg];
    for b_idx in 0..n_blk32 {
        let d_f16 = half::f16::from_f32(0.125);
        q4_raw.extend_from_slice(&d_f16.to_bits().to_le_bytes());
        for j in 0..16 {
            let lo = ((b_idx + j) % 16) as u8;
            let hi = ((b_idx * 3 + j * 7) % 16) as u8;
            q4_raw.push(lo | (hi << 4));
            q4_ref_w[b_idx * 32 + j] = d_f16.to_f32() * ((lo as i32 - 8) as f32);
            q4_ref_w[b_idx * 32 + 16 + j] = d_f16.to_f32() * ((hi as i32 - 8) as f32);
        }
    }
    // BF16 sibling [n_sub, k_gg] (GGUF type 30 = BF16)
    let bf_w: Vec<bf16> = (0..(n_sub * k_gg))
        .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.0625))
        .collect();

    let gguf_path = dir.join("mixed_siblings.gguf");
    // Note GGUF dimension order is reversed `[K, N]`.
    write_gguf_v3(
        &gguf_path,
        &[
            ("q.weight", 8, &[k_gg as u64, n_sub as u64], &q8_raw),
            ("k.weight", 2, &[k_gg as u64, n_sub as u64], &q4_raw),
            (
                "v.weight",
                30,
                &[k_gg as u64, n_sub as u64],
                bytemuck::cast_slice(&bf_w),
            ),
        ],
    );
    let gg_st = SafetensorsFile::open(&gguf_path).unwrap();
    let mut gg_builder = BlobBuilder::with_capacity(0);
    let q8_spec = pack_linear(&gg_st, "q", DType::BF16, None, &mut gg_builder).unwrap();
    let comb_spec =
        pack_combined_linears(&gg_st, &["q", "k", "v"], DType::BF16, &mut gg_builder).unwrap();
    assert!(matches!(q8_spec.encoding, LinearEncoding::Gguf { .. }));
    assert!(matches!(
        comb_spec.encoding,
        LinearEncoding::MixedSiblings { .. }
    ));
    // Compact storage verification: MixedSiblings blob is way smaller than 3 * n_sub * k_gg * 2 BF16 bytes!
    let gg_blob = gg_builder.finish_vec();
    let gg_vmm = VmmAllocation::alloc(&be, gg_blob.len().max(256)).unwrap();
    gg_vmm
        .copy_from_host_async(0, &gg_blob, be.compute_stream())
        .unwrap();
    be.sync_compute().unwrap();

    for &m in &[1usize, 16usize, 32usize] {
        let x_bf: Vec<bf16> = (0..(m * k_gg))
            .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.1))
            .collect();
        let y_comb = run_spec_m(&be, &comb_spec, &gg_vmm, &x_bf, m, k_gg);
        let n_tot = 3 * n_sub;
        let mut ref_comb = vec![0.0f32; m * n_tot];
        for mi in 0..m {
            for ni in 0..n_sub {
                let (mut aq, mut ak, mut av) = (0.0f32, 0.0f32, 0.0f32);
                for ki in 0..k_gg {
                    let xv = x_bf[mi * k_gg + ki].to_f32();
                    aq += xv * q8_ref_w[ni * k_gg + ki];
                    ak += xv * q4_ref_w[ni * k_gg + ki];
                    av += xv * bf_w[ni * k_gg + ki].to_f32();
                }
                ref_comb[mi * n_tot + ni] = aq;
                ref_comb[mi * n_tot + n_sub + ni] = ak;
                ref_comb[mi * n_tot + 2 * n_sub + ni] = av;
            }
        }
        assert!(
            cos_sim(&y_comb, &ref_comb) > 0.9999,
            "GGUF MixedSiblings M={m} cos={}",
            cos_sim(&y_comb, &ref_comb)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_per_layer_fp32_compute_and_dynamic_gguf_q2k_q3k_iq4nl_iq4xs_mix() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(2 << 30).unwrap();
    let dir = std::env::temp_dir().join(format!("dk_nn_v13_mixed_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Per-layer FP32 compute inside a mixed checkpoint:
    //    W_f32[0, 0] = 1.0 + 2^-13 (1.0001220703125), W_f32[0, 1] = -1.0.
    //    In BF16 (7-bit mantissa, 1 ULP at 1.0 = 2^-7 = 0.0078125), 1.0 + 2^-13 rounds to 1.0,
    //    so (1.0 + 2^-13)*1.0 + (-1.0)*1.0 collapses to 0.0 if downcast to BF16!
    //    With true IEEE FP32 GEMM compute, y[0] == +2^-13 (~0.00012207, representable in BF16 output).
    let (n, k) = (64usize, 256usize);
    let delta = 1.0f32 / 8192.0f32; // 2^-13 = 0.0001220703125
    let mut w_f32 = vec![0.0f32; n * k];
    w_f32[0] = 1.0f32 + delta;
    w_f32[1] = -1.0f32;
    for row in 1..n {
        w_f32[row * k] = 1.0f32 + (row as f32) * delta;
        w_f32[row * k + 1] = -1.0f32;
    }
    let w_bf16: Vec<bf16> = (0..(n * k))
        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.0625))
        .collect();
    let w_fp8 = vec![0x38u8; n * k]; // 1.0 in E4M3
    let s_fp8 = [0.5f32];

    let mixed_st_path = dir.join("mixed_fp32_bf16_fp8.safetensors");
    write_safetensors(
        &mixed_st_path,
        &[
            (
                "f32_lin.weight",
                "F32",
                &[n, k],
                bytemuck::cast_slice(&w_f32),
            ),
            (
                "bf16_lin.weight",
                "BF16",
                &[n, k],
                bytemuck::cast_slice(&w_bf16),
            ),
            ("fp8_lin.weight", "F8_E4M3", &[n, k], &w_fp8),
            (
                "fp8_lin.weight_scale",
                "F32",
                &[1],
                bytemuck::cast_slice(&s_fp8),
            ),
        ],
    );

    let mixed_st = SafetensorsFile::open(&mixed_st_path).unwrap();
    assert!(mixed_st.has_mixed_non_f32_weights());
    let mut builder = BlobBuilder::with_capacity(0);
    let f32_spec = pack_linear(&mixed_st, "f32_lin", DType::BF16, None, &mut builder).unwrap();
    assert!(
        matches!(
            f32_spec.encoding,
            LinearEncoding::Dense {
                dtype: DType::F32,
                ..
            }
        ),
        "expected F32 Dense encoding in mixed checkpoint, got {:?}",
        f32_spec.encoding
    );
    assert!(f32_spec.needs_quant_scratch());
    let comb_mixed_spec = pack_combined_linears(
        &mixed_st,
        &["f32_lin", "bf16_lin", "fp8_lin"],
        DType::BF16,
        &mut builder,
    )
    .unwrap();
    assert!(matches!(
        comb_mixed_spec.encoding,
        LinearEncoding::MixedSiblings { .. }
    ));
    let blob = builder.finish_vec();
    let vmm = VmmAllocation::alloc(&be, blob.len().max(256)).unwrap();
    vmm.copy_from_host_async(0, &blob, be.compute_stream())
        .unwrap();
    be.sync_compute().unwrap();

    for &m in &[1usize, 32usize] {
        let mut x_bf = vec![bf16::from_f32(1.0); m * k];
        for mi in 0..m {
            for ki in 2..k {
                x_bf[mi * k + ki] = bf16::from_f32(0.0);
            }
        }
        let y_f32 = run_spec_m(&be, &f32_spec, &vmm, &x_bf, m, k);
        assert!(
            (y_f32[0] - delta).abs() < 1e-6,
            "FP32 mantissa cancellation test failed at M={m}: got {}, expected {}",
            y_f32[0],
            delta
        );
        let y_comb = run_spec_m(&be, &comb_mixed_spec, &vmm, &x_bf, m, k);
        assert!(
            (y_comb[0] - delta).abs() < 1e-6,
            "MixedSiblings FP32 mantissa test failed at M={m}: got {}, expected {}",
            y_comb[0],
            delta
        );
    }

    // Also verify legacy all-F32 checkpoint keeps BF16 Tensor Core downcast:
    let pure_f32_path = dir.join("pure_f32_legacy.safetensors");
    write_safetensors(
        &pure_f32_path,
        &[("lin.weight", "F32", &[n, k], bytemuck::cast_slice(&w_f32))],
    );
    let pure_st = SafetensorsFile::open(&pure_f32_path).unwrap();
    assert!(!pure_st.has_mixed_non_f32_weights());
    let mut layout = WindowBlobSink::measure();
    pack_linear(&pure_st, "lin", DType::BF16, None, &mut layout).unwrap();
    assert_eq!(layout.len(), n * k * 2);
    let mut pure_b = BlobBuilder::with_capacity(0);
    let pure_spec = pack_linear(&pure_st, "lin", DType::BF16, None, &mut pure_b).unwrap();
    assert_eq!(layout.next_offset(), pure_b.next_offset());
    assert!(matches!(
        pure_spec.encoding,
        LinearEncoding::Dense {
            dtype: DType::BF16,
            ..
        }
    ));

    // 2. Unsloth Dynamic 2.0-style GGUF mixing F32 (0), Q2_K (10), Q3_K (11), IQ4_NL (20), IQ4_XS (23)
    let n_blk256 = (n * k) / 256;
    let n_blk32 = (n * k) / 32;
    let d_pos = half::f16::from_f32(0.0625).to_bits().to_le_bytes();
    let dmin_pos = half::f16::from_f32(0.03125).to_bits().to_le_bytes();

    // Q2_K: 84 bytes per 256 elems
    let mut q2k_raw = Vec::with_capacity(n_blk256 * 84);
    for b in 0..n_blk256 {
        for s in 0..16 {
            let sc = ((b + s) % 15 + 1) as u8;
            let mn = ((b * 3 + s * 5) % 12) as u8;
            q2k_raw.push(sc | (mn << 4));
        }
        for q in 0..64 {
            q2k_raw.push(((b * 7 + q * 13) & 0xFF) as u8);
        }
        q2k_raw.extend_from_slice(&d_pos);
        q2k_raw.extend_from_slice(&dmin_pos);
    }

    // Q3_K: 110 bytes per 256 elems
    let mut q3k_raw = Vec::with_capacity(n_blk256 * 110);
    for b in 0..n_blk256 {
        for h in 0..32 {
            q3k_raw.push(((b * 11 + h * 17) & 0xFF) as u8);
        }
        for q in 0..64 {
            q3k_raw.push(((b * 5 + q * 19) & 0xFF) as u8);
        }
        for s in 0..12 {
            q3k_raw.push(((b * 3 + s * 23) & 0xFF) as u8);
        }
        q3k_raw.extend_from_slice(&d_pos);
    }

    // IQ4_NL: 18 bytes per 32 elems
    let mut iq4nl_raw = Vec::with_capacity(n_blk32 * 18);
    for b in 0..n_blk32 {
        iq4nl_raw.extend_from_slice(&d_pos);
        for j in 0..16 {
            let lo = ((b + j * 3) & 0x0F) as u8;
            let hi = ((b * 5 + j * 7) & 0x0F) as u8;
            iq4nl_raw.push(lo | (hi << 4));
        }
    }

    // IQ4_XS: 136 bytes per 256 elems
    let mut iq4xs_raw = Vec::with_capacity(n_blk256 * 136);
    for b in 0..n_blk256 {
        iq4xs_raw.extend_from_slice(&d_pos);
        let sh: u16 = ((b * 0x1357) & 0xFFFF) as u16;
        iq4xs_raw.extend_from_slice(&sh.to_le_bytes());
        for sl in 0..4 {
            iq4xs_raw.push(((b * 9 + sl * 29) & 0xFF) as u8);
        }
        for q in 0..128 {
            iq4xs_raw.push(((b * 13 + q * 31) & 0xFF) as u8);
        }
    }

    // The codebook types: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S and IQ1_M, with a
    // block's bytes. Any bytes are a block once its scale is finite.
    let codebook_types: [(&str, u32, usize); 7] = [
        ("iq2xxs", 16, 66),
        ("iq2xs", 17, 74),
        ("iq3xxs", 18, 98),
        ("iq1s", 19, 50),
        ("iq3s", 21, 110),
        ("iq2s", 22, 82),
        ("iq1m", 29, 56),
    ];
    let codebook_raw: Vec<Vec<u8>> = codebook_types
        .iter()
        .map(|&(_, ggml_type, bytes)| {
            let mut raw: Vec<u8> = (0..n_blk256 * bytes)
                .map(|i| ((i * 101 + (i / bytes) * 37 + ggml_type as usize * 13) % 251) as u8)
                .collect();
            for blk in raw.chunks_exact_mut(bytes) {
                if ggml_type == 29 {
                    // IQ1_M spreads its scale over the high four bits of its last four words.
                    let d = u16::from_le_bytes(d_pos);
                    for i in 0..4 {
                        let at = 48 + 2 * i + 1;
                        blk[at] = (blk[at] & 0x0F) | ((((d >> (4 * i)) & 0xF) as u8) << 4);
                    }
                } else {
                    blk[..2].copy_from_slice(&d_pos);
                }
            }
            raw
        })
        .collect();

    let w_gg_f32: Vec<f32> = (0..(n * k))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.03125 + delta)
        .collect();

    let dyn_gguf_path = dir.join("unsloth_dynamic_mix.gguf");
    let codebook_names: Vec<String> = codebook_types.iter().map(|(name, _, _)| format!("{name}.weight")).collect();
    let dims = [k as u64, n as u64];
    let mut tensors: Vec<(&str, u32, &[u64], &[u8])> = vec![
        ("f32.weight", 0, &dims, bytemuck::cast_slice(&w_gg_f32)),
        ("q2k.weight", 10, &dims, &q2k_raw),
        ("q3k.weight", 11, &dims, &q3k_raw),
        ("iq4nl.weight", 20, &dims, &iq4nl_raw),
        ("iq4xs.weight", 23, &dims, &iq4xs_raw),
    ];
    for ((name, raw), &(_, ggml_type, _)) in codebook_names.iter().zip(&codebook_raw).zip(&codebook_types) {
        tensors.push((name, ggml_type, &dims, raw));
    }
    write_gguf_v3(&dyn_gguf_path, &tensors);

    let ref_q2k = dinkster_safetensors::gguf::dequantize_gguf_to_f32(10, &q2k_raw, n * k).unwrap();
    let ref_q3k = dinkster_safetensors::gguf::dequantize_gguf_to_f32(11, &q3k_raw, n * k).unwrap();
    let ref_iq4nl =
        dinkster_safetensors::gguf::dequantize_gguf_to_f32(20, &iq4nl_raw, n * k).unwrap();
    let ref_iq4xs =
        dinkster_safetensors::gguf::dequantize_gguf_to_f32(23, &iq4xs_raw, n * k).unwrap();

    let dyn_st = SafetensorsFile::open(&dyn_gguf_path).unwrap();
    assert!(dyn_st.has_mixed_non_f32_weights());
    let mut dyn_b = BlobBuilder::with_capacity(0);
    let s_f32 = pack_linear(&dyn_st, "f32", DType::BF16, None, &mut dyn_b).unwrap();
    let s_q2k = pack_linear(&dyn_st, "q2k", DType::BF16, None, &mut dyn_b).unwrap();
    let s_q3k = pack_linear(&dyn_st, "q3k", DType::BF16, None, &mut dyn_b).unwrap();
    let s_iq4nl = pack_linear(&dyn_st, "iq4nl", DType::BF16, None, &mut dyn_b).unwrap();
    let s_iq4xs = pack_linear(&dyn_st, "iq4xs", DType::BF16, None, &mut dyn_b).unwrap();
    // A codebook layer is multiplied from its blocks, not stored dense.
    let codebook_specs: Vec<LinearSpec> = codebook_types
        .iter()
        .map(|&(name, ggml_type, _)| {
            let spec = pack_linear(&dyn_st, name, DType::BF16, None, &mut dyn_b).unwrap();
            assert!(
                matches!(spec.encoding, LinearEncoding::Gguf { ggml_type: t, .. } if t == ggml_type),
                "{name} packed as {:?}",
                spec.encoding
            );
            spec
        })
        .collect();
    let codebook_refs: Vec<Vec<f32>> = codebook_types
        .iter()
        .zip(&codebook_raw)
        .map(|(&(_, ggml_type, _), raw)| {
            dinkster_safetensors::gguf::dequantize_gguf_to_f32(ggml_type, raw, n * k).unwrap()
        })
        .collect();
    let s_comb = pack_combined_linears(
        &dyn_st,
        &["f32", "q2k", "q3k", "iq4nl", "iq4xs"],
        DType::BF16,
        &mut dyn_b,
    )
    .unwrap();
    assert!(matches!(
        s_f32.encoding,
        LinearEncoding::Dense {
            dtype: DType::F32,
            ..
        }
    ));
    assert!(matches!(
        s_comb.encoding,
        LinearEncoding::MixedSiblings { .. }
    ));

    let dyn_blob = dyn_b.finish_vec();
    let dyn_vmm = VmmAllocation::alloc(&be, dyn_blob.len().max(256)).unwrap();
    dyn_vmm
        .copy_from_host_async(0, &dyn_blob, be.compute_stream())
        .unwrap();
    be.sync_compute().unwrap();

    let cases: [(&str, &LinearSpec, &[f32]); 5] = [
        ("f32", &s_f32, &w_gg_f32),
        ("q2k", &s_q2k, &ref_q2k),
        ("q3k", &s_q3k, &ref_q3k),
        ("iq4nl", &s_iq4nl, &ref_iq4nl),
        ("iq4xs", &s_iq4xs, &ref_iq4xs),
    ];
    let mut each_type: Vec<(&str, &LinearSpec, &[f32])> = cases.to_vec();
    for (((name, _, _), spec), w_ref) in codebook_types.iter().zip(&codebook_specs).zip(&codebook_refs) {
        each_type.push((name, spec, w_ref));
    }

    for &m in &[1usize, 16usize, 32usize] {
        let x_bf: Vec<bf16> = (0..(m * k))
            .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.08))
            .collect();
        for &(tag, spec, w_ref) in &each_type {
            let y = run_spec_m(&be, spec, &dyn_vmm, &x_bf, m, k);
            let mut ref_y = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += x_bf[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                    }
                    ref_y[mi * n + ni] = acc;
                }
            }
            let cs = cos_sim(&y, &ref_y);
            assert!(cs > 0.9999, "Dynamic GGUF {tag} M={m} cos={cs} < 0.9999");
        }
        // Verify 5-way MixedSiblings (F32 + Q2_K + Q3_K + IQ4_NL + IQ4_XS):
        let y_all = run_spec_m(&be, &s_comb, &dyn_vmm, &x_bf, m, k);
        let n_tot = 5 * n;
        let mut ref_all = vec![0.0f32; m * n_tot];
        for mi in 0..m {
            for (ci, (_, _, w_ref)) in cases.iter().enumerate() {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += x_bf[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                    }
                    ref_all[mi * n_tot + ci * n + ni] = acc;
                }
            }
        }
        let cs_all = cos_sim(&y_all, &ref_all);
        assert!(
            cs_all > 0.9999,
            "Dynamic GGUF 5-way MixedSiblings M={m} cos={cs_all} < 0.9999"
        );
    }

    // A prompt's product over FP32 activations, as one product of 16-bit floats: rows a
    // millionth of, level with and far above what FP16 holds all come out finite and within
    // FP16's rounding of the FP64 product, with and without a residual.
    let m = 3usize;
    let row_size = [1.0e-6f32, 1.0, 3.0e5];
    let x_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i * 7 + i / k) % 23) as f32 - 11.0) * 0.08 * row_size[i / k])
        .collect();
    let residual: Vec<f32> = (0..m * n).map(|i| ((i % 13) as f32 - 6.0) * row_size[i / n]).collect();
    let x_vmm = VmmAllocation::alloc(&be, (m * k * 4).max(256)).unwrap();
    let y_vmm = VmmAllocation::alloc(&be, (m * n * 4).max(256)).unwrap();
    let ws_vmm = VmmAllocation::alloc(&be, 64 << 20).unwrap();
    x_vmm
        .copy_from_host_async(0, bytemuck::cast_slice(&x_f32), be.compute_stream())
        .unwrap();
    let ws_base = ws_vmm.as_ptr() as *mut u8;
    let scratch = unsafe {
        LinearScratch {
            q_act_i8: ws_base as *mut i8,
            row_scales: ws_base.add(1 << 20) as *mut f32,
            c_i32: ws_base.add(2 << 20) as *mut i32,
            act_buf: ws_base.add(50 << 20) as *mut c_void,
        }
    };
    for &(tag, spec, w_ref) in &each_type[1..] {
        for with_residual in [false, true] {
            if with_residual {
                y_vmm
                    .copy_from_host_async(0, bytemuck::cast_slice(&residual), be.compute_stream())
                    .unwrap();
            }
            unsafe {
                exec_linear_over_f32(
                    &be,
                    spec,
                    dyn_vmm.as_ptr(),
                    x_vmm.as_ptr(),
                    m,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    if with_residual { EpilogueMode::AddResidual } else { EpilogueMode::None },
                    if with_residual { y_vmm.ptr_offset(0) } else { std::ptr::null_mut() },
                    y_vmm.ptr_offset(0),
                    &scratch,
                    F32ProductInput::RoundedTo16Bits,
                )
                .unwrap();
            }
            be.sync_compute().unwrap();
            let y = y_vmm.download_vec::<f32>(0, m * n).unwrap();
            for mi in 0..m {
                let row = &y[mi * n..(mi + 1) * n];
                let want: Vec<f32> = (0..n)
                    .map(|ni| {
                        let mut acc = if with_residual { residual[mi * n + ni] as f64 } else { 0.0 };
                        for ki in 0..k {
                            acc += x_f32[mi * k + ki] as f64 * w_ref[ni * k + ki] as f64;
                        }
                        acc as f32
                    })
                    .collect();
                assert!(row.iter().all(|v| v.is_finite()), "{tag} row {mi} residual={with_residual} is not finite");
                let cs = cos_sim(row, &want);
                assert!(cs > 0.999_999_5, "{tag} row {mi} residual={with_residual} cos={cs}");
                // Cosine alone cannot detect a missing or incorrect inverse row scale.
                let error_sq: f32 = row.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                let reference_sq: f32 = want.iter().map(|v| v * v).sum();
                let relative_error = (error_sq / reference_sq).sqrt();
                assert!(relative_error < 0.002, "{tag} row {mi} residual={with_residual} relative error={relative_error}");
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
