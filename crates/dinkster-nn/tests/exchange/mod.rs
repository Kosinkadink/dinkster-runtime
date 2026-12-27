//! Rows, ranks and reports for the tests of INT8 attention inside a sequence exchange.
//! The test file gives the heads and their width.
#![allow(dead_code)]

use super::{HEADS, WIDTH};
use anyhow::Result;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{CudaBackend, VmmAllocation};
use dinkster_kernels::{
    dk_set_attention_workspace, exchange_ck_int8_attn_bf16, flash_attn_bf16_strided_out_checked,
    AttentionPrecisionPolicy, AttentionSchedule, AttentionStepContext, ExchangeRecord,
};
use dinkster_nn::multigpu_primitives::{
    exec_usp2d_attention_bf16_strided_out, run_sequence_ranks, settle_rank_pass,
    SequenceAttention, Usp2dScratchLayout,
};
use dinkster_nn::{AttentionBlockGuard, Usp2dConfig};
use half::bf16;
use std::sync::Arc;

pub const ROW: usize = HEADS * WIDTH;

/// Queries, keys and values of `tokens` rows, as BF16 holds them. The keys share a large
/// offset, as the keys of a trained model do, so the kernel centers them on an anchor.
pub struct Rows {
    pub tokens: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl Rows {
    pub fn new(tokens: usize) -> Self {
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

    /// Rows where every query scores the first key about 6.5 above each of the others,
    /// so a row's weights are one large one and a long tail of weights near 0.4/255 of
    /// it that together outweigh it. Rounded to UINT8 in the tile of the large one, the
    /// tail there is nothing.
    pub fn long_tail(tokens: usize) -> Self {
        let mut rows = Self::new(tokens);
        let side: Vec<f32> = (0..ROW).map(|at| if (at * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let held = |value: f32| bf16::from_f32(value).to_f32();
        for (at, q) in rows.q.iter_mut().enumerate() {
            *q = held(0.2 * *q + 0.75 * side[at % ROW]);
        }
        let offset = rows.k[..ROW].to_vec();
        for (at, k) in rows.k.iter_mut().enumerate() {
            let about = offset[at % ROW] + 0.05 * (*k - offset[at % ROW]);
            *k = held(if at < ROW { about + 0.76 * side[at] } else { about });
        }
        rows
    }

    /// For each head and then each of the first `queries` rows, the natural log of the
    /// sum of exp of its scores over the first `keys` keys, in double precision.
    pub fn statistic(&self, queries: usize, keys: usize) -> Vec<f32> {
        let at = |rows: &[f32], row: usize, head: usize| {
            let start = row * ROW + head * WIDTH;
            rows[start..start + WIDTH].iter().map(|&x| x as f64).collect::<Vec<_>>()
        };
        let mut sums = Vec::with_capacity(HEADS * queries);
        for head in 0..HEADS {
            let held: Vec<Vec<f64>> = (0..keys).map(|row| at(&self.k, row, head)).collect();
            for row in 0..queries {
                let query = at(&self.q, row, head);
                let scores: Vec<f64> = held
                    .iter()
                    .map(|key| query.iter().zip(key).map(|(a, b)| a * b).sum::<f64>() / (WIDTH as f64).sqrt())
                    .collect();
                let most = scores.iter().cloned().fold(f64::MIN, f64::max);
                let total: f64 = scores.iter().map(|score| (score - most).exp()).sum();
                sums.push((most + total.ln()) as f32);
            }
        }
        sums
    }

    /// Attention in double precision.
    pub fn exact(&self) -> Vec<f32> {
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

/// `rows` on the device, and after them rows of padding up to `padded` rows. Padding
/// holds large numbers: whatever a model leaves there must not reach the rows beside it.
pub fn upload(backend: &Arc<CudaBackend>, rows: &[f32], padded: usize) -> Result<VmmAllocation> {
    let mut bits: Vec<u16> = rows.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
    bits.resize(padded * ROW, bf16::from_f32(40.0).to_bits());
    let held = VmmAllocation::alloc(backend, bits.len() * 2)?;
    held.copy_from_host_async(0, bytemuck::cast_slice(&bits), backend.compute_stream())?;
    Ok(held)
}

pub fn download(backend: &Arc<CudaBackend>, held: &VmmAllocation, rows: usize) -> Result<Vec<f32>> {
    backend.sync_compute()?;
    let bits = held.download_vec::<u16>(0, rows * ROW)?;
    Ok(bits.into_iter().map(|bits| bf16::from_bits(bits).to_f32()).collect())
}

/// The attention of `rows` on one rank, by the method the installed step asks for.
pub fn one_rank(backend: &Arc<CudaBackend>, rows: &Rows) -> Result<Vec<f32>> {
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

/// INT8 attention of the first `queries` rows of `rows` over its first `keys` keys, as a
/// rank of Ring runs it, with the last `padding` of the queries as padding: the row
/// statistic laid out `[head][row]`, and the output, which held ones.
pub fn partial(
    backend: &Arc<CudaBackend>,
    rows: &Rows,
    queries: usize,
    padding: usize,
    keys: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    backend.bind_thread();
    let held = |all: &[f32], count: usize| upload(backend, &all[..count * ROW], count);
    let (q, k, v) = (held(&rows.q, queries)?, held(&rows.k, keys)?, held(&rows.v, keys)?);
    let out = upload(backend, &vec![1.0; queries * ROW], queries)?;
    let statistic = VmmAllocation::alloc(backend, HEADS * queries * 4)?;
    let (scratch, capacity) = backend.workspace_ptr_and_cap();
    unsafe {
        dk_set_attention_workspace(scratch, capacity);
        exchange_ck_int8_attn_bf16(
            q.as_ptr(), queries * ROW, ROW, k.as_ptr(), keys * ROW, ROW, v.as_ptr(), keys * ROW,
            ROW, out.as_mut_ptr(), queries * ROW, ROW, statistic.as_mut_ptr().cast(), 1,
            queries - padding, queries, keys, HEADS, HEADS, WIDTH, backend.compute_stream(),
        )?;
    }
    let out = download(backend, &out, queries)?;
    Ok((statistic.download_vec::<f32>(0, HEADS * queries)?, out))
}

/// How the ranks of a test reach each other.
#[derive(Clone, Copy)]
pub enum Link {
    /// Each rank's kernels read and write the others' memory.
    Direct,
    /// As devices without peer access are linked.
    Host,
}

/// The same attention with the rows divided among the ranks of `config`.
pub fn divided(backends: &[Arc<CudaBackend>], config: Usp2dConfig, rows: &Rows) -> Result<Vec<f32>> {
    divided_over(Link::Direct, backends, config, rows)
}

pub fn divided_over(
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
    let attention =
        SequenceAttention { heads: HEADS, key_heads: HEADS, head_dim: WIDTH, local: &[] };
    let lanes = backends[..ranks].iter();
    let results = run_sequence_ranks(&clique, config, n, 1, attention, lanes, run_rank)?;
    let mut joined = settle_rank_pass(&clique, results, || ())?.concat();
    joined.truncate(n * ROW);
    Ok(joined)
}

/// The largest difference between two results, as a share of the largest value.
pub fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0f32, |most, x| most.max(x.abs()));
    a.iter().zip(b).fold(0f32, |most, (a, b)| most.max((a - b).abs())) / largest
}

/// Runs `run` under `schedule`, and returns its result with the rows the schedule reports.
pub fn scheduled<T>(schedule: &str, run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<serde_json::Value>)> {
    let schedule = Arc::new(AttentionSchedule::parse(schedule)?);
    let mut step = AttentionStepContext::new(AttentionPrecisionPolicy::AutoExact, 0, 1);
    step.schedule = Some(schedule.clone());
    let _installed = step.install();
    let result = run()?;
    Ok((result, serde_json::from_str(&schedule.report()?)?))
}

/// Runs `run` for a sample that names INT8 attention without a schedule, and returns its
/// result with what its exchanges say they ran for the method.
pub fn naming<T>(run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<String>)> {
    let record = Arc::new(ExchangeRecord::default());
    let mut step = AttentionStepContext::new(AttentionPrecisionPolicy::CkInt8, 0, 1);
    step.exchanged = Some(record.clone());
    let _installed = step.install();
    Ok((run()?, record.said()))
}
