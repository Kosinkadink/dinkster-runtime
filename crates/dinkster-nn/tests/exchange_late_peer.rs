//! A Ring on two devices where one rank starts a second after the other, and the other
//! goes on from its attention to a cuBLASLt product its device has not run before, as a
//! model's linear layers follow its attention the first time it runs. That product does
//! not return while a kernel on the caller's device waits for a peer, and until it
//! returns the peer cannot queue a copy between the devices
//! (`benches/plan_query_during_spin.cu`).
//!
//! The product must be the first on its device, so this file is a process of its own
//! with one test.
#![cfg(feature = "cuda")]

use anyhow::Result;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{BackendKind, BackendRegistry, CudaBackend, DType, VmmAllocation};
use dinkster_kernels::dk_set_attention_workspace;
use dinkster_nn::multigpu_primitives::{
    exec_usp2d_attention_bf16_strided_out, run_sequence_ranks, settle_rank_pass,
    SequenceAttention, Usp2dScratchLayout,
};
use dinkster_nn::{AttentionBlockGuard, Usp2dConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

mod exchange;

use exchange::*;

const HEADS: usize = 4;
const WIDTH: usize = 128;

/// A product of `rows` rows.
fn product(backend: &Arc<CudaBackend>, rows: usize) -> Result<()> {
    let (n, k) = (1536, ROW);
    let held = |bytes: usize| {
        let held = VmmAllocation::alloc(backend, bytes)?;
        held.zero_async(backend.compute_stream())?;
        Ok::<_, anyhow::Error>(held)
    };
    let (a, b, c) = (held(rows * k * 2)?, held(n * k * 2)?, held(rows * n * 2)?);
    let code = backend.column_tile_gemm_code(DType::BF16);
    unsafe {
        backend.gemm_float_plan_raw(
            a.as_ptr(), b.as_ptr(), std::ptr::null(), c.as_mut_ptr(), rows, n, k, code, 1.0, 0.0,
        )?;
    }
    backend.sync_compute()
}

#[test]
fn a_ring_ends_when_the_rank_ahead_goes_on_to_its_first_product() -> Result<()> {
    if BackendRegistry::resolve_default_kind()? != BackendKind::Cuda
        || CudaBackend::device_count() < 2
    {
        return Ok(());
    }
    let backends = (0..2)
        .map(|device| CudaBackend::new_on_device(device, 1 << 30))
        .collect::<Result<Vec<_>>>()?;
    let rows = Rows::new(360);
    let (n, linked) = (rows.tokens, Usp2dConfig::new(1, 2, false)?);
    let hosted = linked.through_host_memory()?;
    let bytes = |config: Usp2dConfig| config.required_large_cap_bytes(1, n, HEADS, HEADS, WIDTH);
    let clique = MultiGpuCommClique::new(backends.clone(), 16384, bytes(linked).max(bytes(hosted)))?;
    // Devices without a link to each other run the same Ring through host memory.
    let config = if clique.has_direct_p2p() { linked } else { hosted };
    let local = config.partition_seq(n).1;

    // The attention of the rows. With `apart`, the second rank is a second late and the
    // first runs a product after its attention.
    let ring = |apart: bool| {
        let run_rank = |rank: dinkster_nn::SequenceRank<'_>, backend: &Arc<CudaBackend>| {
            let layout = Usp2dScratchLayout::plan(0, rank.config, 1, n, HEADS, WIDTH);
            let held = |all: &[f32]| {
                let start = rank.rank * local;
                upload(backend, &all[start * ROW..(start + local) * ROW], local)
            };
            let (q, k, v) = (held(&rows.q)?, held(&rows.k)?, held(&rows.v)?);
            let out = VmmAllocation::alloc(backend, local * ROW * 2)?;
            let scratch = VmmAllocation::alloc(backend, layout.total_bytes.max(256))?;
            // Dropped before the memory above: a rank that fails drains its device first.
            let rank = rank;
            let (kernel_scratch, capacity) = backend.workspace_ptr_and_cap();
            let exchange = rank.attention(backend, scratch.as_mut_ptr().cast(), &layout)?;
            rank.meet()?;
            if apart && rank.rank == 1 {
                std::thread::sleep(Duration::from_secs(1));
            }
            let _block = AttentionBlockGuard::new(0);
            unsafe {
                dk_set_attention_workspace(kernel_scratch, capacity);
                exec_usp2d_attention_bf16_strided_out(
                    q.as_ptr(), local * ROW, ROW, k.as_ptr(), local * ROW, ROW, v.as_ptr(),
                    local * ROW, ROW, out.as_mut_ptr(), local * ROW, ROW, 1, local, HEADS,
                    HEADS, WIDTH, false, Some(&exchange),
                )?;
            }
            if apart && rank.rank == 0 {
                product(backend, local)?;
            }
            let mine = download(backend, &out, local)?;
            drop(exchange);
            rank.finish();
            Ok(mine)
        };
        let attention =
            SequenceAttention { heads: HEADS, key_heads: HEADS, head_dim: WIDTH, local: &[] };
        let results =
            run_sequence_ranks(&clique, config, n, 1, attention, backends.iter(), run_rank)?;
        Ok::<_, anyhow::Error>(settle_rank_pass(&clique, results, || ())?.concat())
    };

    // Together first, so that every kernel of the exchange has run on both devices and
    // the product is all that is new to one.
    let together = ring(false)?;
    let from_exact = apart(&together, &rows.exact());
    assert!(from_exact < 0.01, "Ring is {from_exact} from exact attention");

    // Ranks that stopped each other would never return. After 20 s they are released as
    // a failed rank releases its peers, and the test fails.
    let (ended, released) = (AtomicBool::new(false), AtomicBool::new(false));
    let late = std::thread::scope(|scope| {
        scope.spawn(|| {
            for _ in 0..400 {
                if ended.load(Ordering::Acquire) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            released.store(true, Ordering::Release);
            (0..2).for_each(|rank| clique.mark_rank_failed(rank));
        });
        let late = ring(true);
        ended.store(true, Ordering::Release);
        late
    });
    assert!(!released.load(Ordering::Acquire), "the ranks did not end by themselves");
    assert_eq!(late?, together, "a late rank changed what the Ring found");
    Ok(())
}
