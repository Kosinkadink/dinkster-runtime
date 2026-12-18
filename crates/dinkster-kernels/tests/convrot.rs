#![cfg(dk_has_cuda_kernels)]

use dinkster_hal::{BackendKind, ComputeBackend, CudaBackend, VmmAllocation};
use dinkster_kernels::launch_quantize_int8_rowwise_convrot64_kernel;

#[test]
fn convrot_batches_match_small_rows_within_the_device_budget() -> anyhow::Result<()> {
    if CudaBackend::device_count_for(BackendKind::Cuda) == 0 {
        return Ok(());
    }
    let be = CudaBackend::open_kind(BackendKind::Cuda, 0, 2 << 30)?;
    let stream = be.compute_stream();
    for width in [4096, 5376] {
        let rows: Vec<u8> = (0..8 * width)
            .flat_map(|i| half::bf16::from_f32((i % 113) as f32 - 51.0).to_le_bytes())
            .collect();
        let input = VmmAllocation::alloc(&be, rows.len() * 2)?;
        input.copy_from_host_async(0, &rows, stream)?;
        input.copy_from_host_async(rows.len(), &rows, stream)?;
        let output = VmmAllocation::alloc(&be, 16 * width)?;
        let scales = VmmAllocation::alloc(&be, 16 * 4)?;
        let quantize = |count: usize| -> anyhow::Result<_> {
            unsafe {
                launch_quantize_int8_rowwise_convrot64_kernel(
                    input.as_ptr(),
                    output.as_mut_ptr(),
                    scales.as_mut_ptr(),
                    count as i64,
                    width as i64,
                    256,
                    2,
                    false,
                    0,
                    0,
                    std::ptr::null(),
                    0.0,
                    stream,
                );
            }
            let mut bytes = vec![0; count * width];
            let mut factors = vec![0; count * 4];
            output.copy_to_host_sync(0, &mut bytes)?;
            scales.copy_to_host_sync(0, &mut factors)?;
            Ok((bytes, factors))
        };
        // Eight rows use the small-batch fallback. The larger launch must not
        // inflate the driver's stack beyond the grant even if its output matches.
        let (reference, factors) = quantize(8)?;
        let (batch, scales) = quantize(16)?;
        assert!(batch == reference.repeat(2));
        assert_eq!(scales, factors.repeat(2));
        be.memory_telemetry();
        assert!(be.allocated_vram_bytes() <= be.vram_budget_bytes());
    }
    Ok(())
}
