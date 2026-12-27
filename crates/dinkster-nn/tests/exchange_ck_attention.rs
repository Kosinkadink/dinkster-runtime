//! INT8 attention inside a sequence exchange: Ulysses runs it over whole heads and Ring
//! over part of a row's keys at a time, each reporting what it ran.
//!
//! The ranks share one device, so this file is a process of its own with one test.
#![cfg(feature = "cuda")]

use anyhow::Result;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{BackendKind, BackendRegistry, CudaBackend, VmmAllocation};
use dinkster_kernels::{
    dk_set_attention_workspace, flash_attn_bf16_strided_out_checked, AttentionPrecisionPolicy,
    AttentionSchedule, AttentionStepContext,
};
use dinkster_nn::multigpu_primitives::{
    exec_usp2d_attention_bf16_strided_out, run_sequence_ranks, settle_rank_pass,
    Usp2dScratchLayout,
};
use dinkster_nn::{AttentionBlockGuard, Usp2dConfig};
use half::bf16;
use std::sync::Arc;

const HEADS: usize = 4;
const WIDTH: usize = 128;
const ROW: usize = HEADS * WIDTH;

/// Queries, keys and values of `tokens` rows, as BF16 holds them. The keys share a large
/// offset, as the keys of a trained model do, so the kernel centers them on an anchor.
struct Rows {
    tokens: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Rows {
    fn new(tokens: usize) -> Self {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let held = |value: f32| bf16::from_f32(value).to_f32();
        let offset: Vec<f32> = (0..ROW).map(|_| 3.0 * next()).collect();
        let q = (0..tokens * ROW).map(|_| held(1.5 * next())).collect();
        let k = (0..tokens * ROW).map(|at| held(offset[at % ROW] + 1.5 * next())).collect();
        let v = (0..tokens * ROW).map(|_| held(next())).collect();
        Self { tokens, q, k, v }
    }

    /// Attention in double precision.
    fn exact(&self) -> Vec<f32> {
        let n = self.tokens;
        let mut out = vec![0f32; n * ROW];
        let mut scores = vec![0f64; n];
        for head in 0..HEADS {
            let at = |rows: &[f32], row: usize| {
                let start = row * ROW + head * WIDTH;
                rows[start..start + WIDTH].iter().map(|&x| x as f64).collect::<Vec<_>>()
            };
            let keys: Vec<Vec<f64>> = (0..n).map(|row| at(&self.k, row)).collect();
            for row in 0..n {
                let query = at(&self.q, row);
                for (score, key) in scores.iter_mut().zip(&keys) {
                    let dot: f64 = query.iter().zip(key).map(|(a, b)| a * b).sum();
                    *score = dot / (WIDTH as f64).sqrt();
                }
                let most = scores.iter().cloned().fold(f64::MIN, f64::max);
                let total: f64 = scores.iter().map(|score| (score - most).exp()).sum();
                let mut sum = vec![0f64; WIDTH];
                for (key, score) in scores.iter().enumerate() {
                    let p = (score - most).exp() / total;
                    let value = &self.v[key * ROW + head * WIDTH..][..WIDTH];
                    sum.iter_mut().zip(value).for_each(|(sum, &x)| *sum += p * x as f64);
                }
                let start = row * ROW + head * WIDTH;
                out[start..start + WIDTH].iter_mut().zip(&sum).for_each(|(o, &x)| *o = x as f32);
            }
        }
        out
    }
}

fn upload(backend: &Arc<CudaBackend>, rows: &[f32], padded: usize) -> Result<VmmAllocation> {
    let mut bits: Vec<u16> = rows.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
    bits.resize(padded * ROW, 0);
    let held = VmmAllocation::alloc(backend, bits.len() * 2)?;
    held.copy_from_host_async(0, bytemuck::cast_slice(&bits), backend.compute_stream())?;
    Ok(held)
}

fn download(backend: &Arc<CudaBackend>, held: &VmmAllocation, rows: usize) -> Result<Vec<f32>> {
    backend.sync_compute()?;
    let bits = held.download_vec::<u16>(0, rows * ROW)?;
    Ok(bits.into_iter().map(|bits| bf16::from_bits(bits).to_f32()).collect())
}

/// The attention of `rows` on one rank, by the method the installed step asks for.
fn one_rank(backend: &Arc<CudaBackend>, rows: &Rows) -> Result<Vec<f32>> {
    backend.bind_thread();
    let n = rows.tokens;
    let (q, k, v) =
        (upload(backend, &rows.q, n)?, upload(backend, &rows.k, n)?, upload(backend, &rows.v, n)?);
    let out = VmmAllocation::alloc(backend, n * ROW * 2)?;
    let (scratch, capacity) = backend.workspace_ptr_and_cap();
    let _block = AttentionBlockGuard::new(0);
    unsafe {
        dk_set_attention_workspace(scratch, capacity);
        flash_attn_bf16_strided_out_checked(
            q.as_ptr(), n * ROW, ROW, k.as_ptr(), n * ROW, ROW, v.as_ptr(), n * ROW, ROW,
            out.as_mut_ptr(), n * ROW, ROW, 1, n, n, HEADS, HEADS, WIDTH, false,
            backend.compute_stream(),
        )?;
    }
    download(backend, &out, n)
}

/// How the ranks of a test reach each other.
#[derive(Clone, Copy)]
enum Link {
    /// Each rank's kernels read and write the others' memory.
    Direct,
    /// As devices without peer access are linked.
    Host,
}

/// The same attention with the rows divided among the ranks of `config`.
fn divided(backends: &[Arc<CudaBackend>], config: Usp2dConfig, rows: &Rows) -> Result<Vec<f32>> {
    divided_over(Link::Direct, backends, config, rows)
}

fn divided_over(
    link: Link,
    backends: &[Arc<CudaBackend>],
    config: Usp2dConfig,
    rows: &Rows,
) -> Result<Vec<f32>> {
    let ranks = config.world_size();
    let n = rows.tokens;
    let local = config.partition_seq(n).1;
    let bytes = config.required_large_cap_bytes(1, n, HEADS, HEADS, WIDTH);
    let group = backends[..ranks].to_vec();
    let clique = match link {
        Link::Direct => MultiGpuCommClique::new(group, 16384, bytes)?,
        Link::Host => MultiGpuCommClique::through_host_memory(group, 16384, bytes)?,
    };
    let run_rank = |rank: dinkster_nn::SequenceRank<'_>, backend: &Arc<CudaBackend>| {
        let layout = Usp2dScratchLayout::plan(0, rank.config, 1, n, HEADS, WIDTH);
        let held = |all: &[f32]| {
            let (start, end) = ((rank.rank * local).min(n), ((rank.rank + 1) * local).min(n));
            upload(backend, &all[start * ROW..end * ROW], local)
        };
        let (q, k, v) = (held(&rows.q)?, held(&rows.k)?, held(&rows.v)?);
        let out = VmmAllocation::alloc(backend, local * ROW * 2)?;
        let scratch = VmmAllocation::alloc(backend, layout.total_bytes.max(256))?;
        let (kernel_scratch, capacity) = backend.workspace_ptr_and_cap();
        let exchange = rank.attention(backend, scratch.as_mut_ptr().cast(), &layout)?;
        rank.meet()?;
        let _block = AttentionBlockGuard::new(0);
        unsafe {
            dk_set_attention_workspace(kernel_scratch, capacity);
            exec_usp2d_attention_bf16_strided_out(
                q.as_ptr(), local * ROW, ROW, k.as_ptr(), local * ROW, ROW, v.as_ptr(),
                local * ROW, ROW, out.as_mut_ptr(), local * ROW, ROW, 1, local, HEADS, HEADS,
                WIDTH, false, Some(&exchange),
            )?;
        }
        let mine = download(backend, &out, local)?;
        drop(exchange);
        rank.finish();
        Ok(mine)
    };
    let results = run_sequence_ranks(&clique, config, n, 1, backends[..ranks].iter(), run_rank)?;
    let mut joined = settle_rank_pass(&clique, results, || ())?.concat();
    joined.truncate(n * ROW);
    Ok(joined)
}

/// The largest difference between two results, as a share of the largest value.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0f32, |most, x| most.max(x.abs()));
    a.iter().zip(b).fold(0f32, |most, (a, b)| most.max((a - b).abs())) / largest
}

/// Runs `run` under `schedule`, and returns its result with the rows the schedule reports.
fn scheduled<T>(schedule: &str, run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<serde_json::Value>)> {
    let schedule = Arc::new(AttentionSchedule::parse(schedule)?);
    let mut step = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 0, 1);
    step.schedule = Some(schedule.clone());
    let _installed = step.install();
    let result = run()?;
    Ok((result, serde_json::from_str(&schedule.report()?)?))
}

#[test]
fn an_exchange_runs_the_int8_attention_a_schedule_asks_for() -> Result<()> {
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    if BackendRegistry::resolve_default_kind()? != BackendKind::Cuda
        || CudaBackend::device_count() == 0
    {
        return Ok(());
    }
    let backends = (0..4)
        .map(|_| CudaBackend::new_on_device(0, 1 << 30))
        .collect::<Result<Vec<_>>>()?;
    const CK: &str = r#"{"dense":"ck_int8"}"#;
    const REQUIRED: &str = r#"{"dense":"ck_int8","require":true}"#;
    // Every rank reports the same row for the one block.
    let ran = |rows: &[serde_json::Value], exchange: &str| {
        assert_eq!(rows.len(), 1, "{rows:?}");
        let field = |name: &str| rows[0][name].as_str().map(str::to_owned);
        let expected = ["ck_int8", exchange, "ck_int8", "self"].map(|text| Some(text.to_owned()));
        assert_eq!(["requested", "actual", "kernel", "site"].map(field), expected, "{rows:?}");
        assert!(rows[0]["reason"].is_null(), "{rows:?}");
    };

    // 360 tokens divide among two, three and four ranks; 301 leave the last rank padding.
    for tokens in [360, 301] {
        let rows = Rows::new(tokens);
        let exact = rows.exact();
        let (int8, report) = scheduled(CK, || one_rank(&backends[0], &rows))?;
        assert_eq!(report[0]["actual"], "ck_int8", "{report:?}");
        let rounding = apart(&int8, &exact);
        assert!(rounding > 0.002 && rounding < 0.08, "INT8 on one rank is {rounding} from exact");

        // Each rank of a head split runs whole attention for its heads over the keys
        // one rank holds, in their order. INT8 rounds per head, so the result is that of
        // one rank. The rows of padding are zero here, which leaves the query scales of
        // the rows beside them as they were.
        for heads in [2, 4] {
            let config = Usp2dConfig::new(heads, 1, false)?;
            let (split, report) = scheduled(REQUIRED, || divided(&backends, config, &rows))?;
            ran(&report, "ulysses");
            assert_eq!(split, int8, "{heads} ranks of whole heads, {tokens} tokens");
        }

        // Ring joins what each rank found over part of the keys. It rounds each part by
        // itself, so it is another rounding of the same attention, as near to exact
        // attention as INT8 on one rank is.
        for (heads, ring) in [(1, 2), (1, 3), (1, 4), (2, 2)] {
            let config = Usp2dConfig::new(heads, ring, false)?;
            let (split, report) = scheduled(REQUIRED, || divided(&backends, config, &rows))?;
            ran(&report, "ring");
            let from_exact = apart(&split, &exact);
            assert!(
                from_exact < 1.5 * rounding,
                "{heads} by {ring} ranks, {tokens} tokens: {from_exact} from exact, one rank {rounding}"
            );
            // The exact exchange of the same ranks is nearer still: INT8 ran.
            let bf16 = divided(&backends, config, &rows)?;
            assert!(apart(&bf16, &exact) < 0.5 * from_exact, "{heads} by {ring} ranks");
            // A sample that names the method without a schedule gets it in Ring as it
            // does on one rank.
            let named = {
                let step = AttentionStepContext::new(AttentionPrecisionPolicy::CkInt8, 0, 1);
                let _installed = step.install();
                divided(&backends, config, &rows)?
            };
            assert_eq!(named, split, "{heads} by {ring} ranks, the method named without a schedule");
            // Ranks without peer access pass keys and values through host memory and
            // attend over the same rows.
            if heads == 1 {
                let through = |rows| divided_over(Link::Host, &backends, config, rows);
                assert_eq!(through(&rows)?, bf16, "{ring} ranks through host memory");
                let (int8, report) = scheduled(REQUIRED, || through(&rows))?;
                ran(&report, "ring");
                assert_eq!(int8, split, "{ring} ranks through host memory, INT8");
                // Keys and values sent as FP8 arrive the same either way.
                let packed = Usp2dConfig::new(1, ring, true)?;
                let direct = divided(&backends, packed, &rows)?;
                assert_ne!(direct, bf16, "FP8 transfers left the result as it was");
                let hosted = divided_over(Link::Host, &backends, packed, &rows)?;
                assert_eq!(hosted, direct, "{ring} ranks through host memory, FP8 transfers");
            }
        }
    }

    // A sequence below the length INT8 attention starts at: a preferred method gives way
    // with the reason, a required one ends the pass before anything is reported.
    let short = Rows::new(96);
    let config = Usp2dConfig::new(1, 2, false)?;
    let (split, report) = scheduled(CK, || divided(&backends, config, &short))?;
    assert_eq!(report.len(), 1, "{report:?}");
    assert_eq!(report[0]["actual"], "ring");
    assert_eq!(report[0]["reason"], "Sequence is below the quantized attention threshold");
    assert!(report[0].get("kernel").is_none());
    assert_eq!(split, divided(&backends, config, &short)?);
    let schedule = Arc::new(AttentionSchedule::parse(REQUIRED)?);
    let refused = {
        let mut step = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 0, 1);
        step.schedule = Some(schedule.clone());
        let _installed = step.install();
        divided(&backends, config, &short).unwrap_err().to_string()
    };
    assert!(refused.contains("Required ck_int8 unavailable in ring at step 0, block 0"), "{refused}");
    assert_eq!(schedule.report()?, "[]");
    // The ranks run the next pass.
    assert_eq!(divided(&backends, config, &short)?, split);
    Ok(())
}
