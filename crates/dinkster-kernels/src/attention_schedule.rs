use super::{AttentionOptions, AttentionPrecisionPolicy as Method, AttentionStepContext};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, collections::BTreeSet, ffi::c_void, sync::Arc, sync::Mutex};

fn method<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Method, D::Error> {
    Method::from_name(&String::deserialize(d)?).map_err(serde::de::Error::custom)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Interval {
    start: u16,
    end: u16,
    #[serde(default)]
    blocks: Vec<usize>,
    #[serde(deserialize_with = "method")]
    method: Method,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sparse {
    #[serde(deserialize_with = "method")]
    method: Method,
    start: u16,
    end: u16,
    min_tokens: u32,
    #[serde(default)]
    dense_blocks: Vec<usize>,
    #[serde(default)]
    tau_milli: u16,
    #[serde(default)]
    topk_permille: u16,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum AttentionSite {
    #[serde(rename = "self")]
    SelfAttention,
    TextCross,
    ImageCross,
    /// The collective already resolved self-attention before starting the ranks.
    Exchange,
}

#[derive(Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
struct Dispatch {
    step: usize,
    block: usize,
    site: AttentionSite,
    requested: &'static str,
    actual: &'static str,
    /// The method a sequence exchange ran in place of its exact attention.
    #[serde(skip_serializing_if = "Option::is_none")]
    kernel: Option<&'static str>,
    reason: Option<&'static str>,
}

/// What the sequence exchange of one pass runs in each block, settled before a rank starts.
#[derive(Debug)]
pub struct ExchangePlan {
    /// By block: a method every rank runs inside the exchange, exact attention on every
    /// rank, or nothing settled.
    methods: Vec<Option<Method>>,
}

/// What a sample's sequence-split passes ran for a method the sample names without a
/// schedule, which reports nothing by itself: by method and exchange, in how many
/// blocks of how many passes the exchange ran the method, and in how many exact
/// attention replaced it and why. A sampler that wants to know sets one in the step
/// context (`AttentionStepContext::exchanged`).
#[derive(Debug, Default)]
pub struct ExchangeRecord(Mutex<BTreeMap<(&'static str, &'static str), ExchangeOutcome>>);

#[derive(Debug, Default)]
struct ExchangeOutcome {
    ran: usize,
    replaced: BTreeMap<&'static str, usize>,
}

impl ExchangeRecord {
    fn note(&self, method: Method, exchange: &'static str, replaced: Option<&'static str>) {
        let mut outcomes = self.0.lock().unwrap();
        let outcome = outcomes.entry((method.as_str(), exchange)).or_default();
        match replaced {
            Some(reason) => *outcome.replaced.entry(reason).or_default() += 1,
            None => outcome.ran += 1,
        }
    }

    /// A clause for each method and exchange: that the exchange ran the method, that
    /// exact attention replaced it and why, or how often each happened.
    pub fn said(&self) -> Vec<String> {
        let outcomes = self.0.lock().unwrap();
        let mut said = Vec::new();
        for ((method, exchange), outcome) in outcomes.iter() {
            let reasons: Vec<&str> = outcome.replaced.keys().copied().collect();
            let calls = outcome.ran + outcome.replaced.values().sum::<usize>();
            match (outcome.ran, reasons.as_slice()) {
                (_, []) => said.push(format!("{method} attention ran in {exchange}")),
                (0, reasons) => said.extend(reasons.iter().map(|reason| {
                    format!("{method} attention gave way to exact attention in {exchange}: {reason}")
                })),
                (ran, reasons) => said.push(format!(
                    "{method} attention ran in {ran} of {calls} {exchange} attention calls and \
                     gave way to exact attention in the others: {}",
                    reasons.join(", ")
                )),
            }
        }
        said
    }
}

/// The methods a sequence exchange can run in place of exact attention. Ulysses runs
/// one over whole heads. Ring runs it over part of a row's keys at a time and needs the
/// row statistic from it that `dk_lse_ring_update_bf16` combines.
fn exchange_runs(method: Method) -> bool {
    method == Method::CkInt8
}

/// What one rank runs for the exchange of the block it is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeAttention {
    /// Nothing was settled: Ring makes its own exact call, and a whole-head call is
    /// dispatched as a call outside an exchange is.
    Unsettled,
    /// Exact attention on every rank.
    Exact,
    CkInt8,
}

/// One attention call of every block of a sequence-split pass, as one rank makes it:
/// the exchange's own, or a call the rank makes by itself with its share of the sequence
/// as queries. `for_exchange` settles a pass from these before a rank starts.
#[derive(Clone, Copy, Debug)]
pub struct PassAttention {
    /// `AttentionSite::Exchange` for the exchange's own call.
    pub site: AttentionSite,
    pub rank: usize,
    /// Ring's call, over part of a row's keys.
    pub partial: bool,
    /// The most rows of queries and of keys one call is given.
    pub queries: usize,
    pub keys: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    /// Bytes of attention workspace on the rank's device.
    pub scratch: usize,
}

impl PassAttention {
    /// Why this call cannot run `method`, one of those `exchange_runs`. `tokens` is the
    /// length of the whole sequence, which decides for the exchange: a rank's share of
    /// it is not a shorter attention. A call a rank makes by itself is held to what the
    /// same call is held to outside a split.
    fn declines(&self, method: Method, tokens: usize) -> Option<&'static str> {
        debug_assert!(exchange_runs(method));
        let own = self.site == AttentionSite::Exchange;
        let kernels = super::active_kernel_vtable();
        let supported = match self.partial {
            true => kernels.dk_ck_int8_partial_attn_bf16.is_some(),
            false => kernels.supports_ck_int8_sdpa,
        };
        let (heads, key_heads) = (self.heads, self.key_heads);
        let fits = |scratch: fn(usize, usize, usize, usize, usize, usize) -> usize| {
            scratch(1, heads / key_heads, self.queries, 1, self.keys, self.head_dim)
                <= self.scratch
        };
        if (own && tokens < 128) || (!own && self.queries.min(self.keys) < 128) {
            Some("Sequence is below the quantized attention threshold")
        } else if key_heads == 0
            || heads % key_heads != 0
            || !matches!(self.head_dim, 64 | 128 | 256)
        {
            Some("Requested kernel declined this attention layout")
        } else if !supported
            || !fits(match self.partial {
                true => ck_int8_partial_scratch_bytes,
                false => super::ck_int8_sdpa_scratch_bytes,
            })
        {
            Some("Requested kernel unavailable for this device, shape or managed workspace")
        } else {
            None
        }
    }
}

/// Scratch of `dk_ck_int8_partial_attn_bf16`: that of the whole-attention call and one
/// float for each query row.
pub fn ck_int8_partial_scratch_bytes(
    b: usize,
    hq: usize,
    lq: usize,
    hkv: usize,
    lk: usize,
    head_dim: usize,
) -> usize {
    super::ck_int8_sdpa_scratch_bytes(b, hq, lq, hkv, lk, head_dim) + ((b * hq * lq * 4 + 255) & !255)
}

/// One sampling call, shared by its rank threads. Intervals are half-open in
/// thousandths of the full sample. Later matching rows override earlier rows.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionSchedule {
    #[serde(deserialize_with = "method")]
    dense: Method,
    #[serde(default)]
    intervals: Vec<Interval>,
    sparse: Option<Sparse>,
    #[serde(default)]
    pub(crate) require: bool,
    #[serde(skip)]
    dispatches: Mutex<BTreeSet<Dispatch>>,
}

impl AttentionSchedule {
    pub fn parse(json: &str) -> Result<Self> {
        let plan: Self = serde_json::from_str(json)?;
        let dense = |m| {
            !matches!(
                m,
                Method::SolSparse | Method::SparkSparse | Method::HybridLossless
            )
        };
        ensure!(
            dense(plan.dense),
            "Expected a concrete dense attention method"
        );
        for row in &plan.intervals {
            ensure!(
                row.start < row.end && row.end <= 1000 && dense(row.method),
                "Invalid dense attention interval"
            );
        }
        if let Some(s) = &plan.sparse {
            ensure!(
                s.start < s.end && s.end <= 1000,
                "Invalid sparse attention interval"
            );
            ensure!(
                match s.method {
                    Method::SolSparse => s.tau_milli > 0 && s.topk_permille == 0,
                    Method::SparkSparse =>
                        (1..=1000).contains(&s.topk_permille) && s.tau_milli == 0,
                    _ => false,
                },
                "Expected SOL with a positive threshold or Spark with a keep percentage"
            );
        }
        Ok(plan)
    }

    pub fn report(&self) -> Result<String> {
        Ok(serde_json::to_string(&*self.dispatches.lock().unwrap())?)
    }

    pub(crate) fn select(
        &self,
        ctx: &AttentionStepContext,
        block: usize,
        tokens: usize,
    ) -> AttentionOptions {
        let progress = (ctx.step_idx as u128 * 1000 / ctx.total_steps.max(1) as u128) as u16;
        let dense = self
            .intervals
            .iter()
            .rev()
            .find(|row| {
                (row.start..row.end).contains(&progress)
                    && (row.blocks.is_empty() || row.blocks.contains(&block))
            })
            .map_or(self.dense, |row| row.method);
        let mut options = AttentionOptions::from_policy(dense);
        if let Some(s) = &self.sparse {
            if ctx.site == AttentionSite::SelfAttention
                && (s.start..s.end).contains(&progress)
                && !s.dense_blocks.contains(&block)
                && tokens >= s.min_tokens as usize
            {
                options.policy = s.method;
                options.fallback_policy = dense;
                options.min_tokens = s.min_tokens.max(128);
                options.tau_milli = s.tau_milli;
                options.topk_permille = s.topk_permille;
            }
        }
        options
    }

    pub(crate) fn record(
        &self,
        ctx: &AttentionStepContext,
        block: usize,
        requested: Method,
        actual: &'static str,
        reason: Option<&'static str>,
    ) {
        self.record_kernel(ctx, block, requested, actual, None, reason);
    }

    fn record_kernel(
        &self,
        ctx: &AttentionStepContext,
        block: usize,
        requested: Method,
        actual: &'static str,
        kernel: Option<&'static str>,
        reason: Option<&'static str>,
    ) {
        self.dispatches.lock().unwrap().insert(Dispatch {
            step: ctx.step_idx,
            block,
            site: ctx.site,
            requested: requested.as_str(),
            actual,
            kernel,
            reason,
        });
    }
}

impl AttentionStepContext {
    /// The context for a call that runs exact attention whatever the sample names.
    pub fn exact(mut self) -> Self {
        self.policy = Method::AutoExact;
        self.options = AttentionOptions::from_policy(self.policy);
        self
    }

    /// Settle the whole logical pass before any rank starts. `calls` are the attention
    /// calls every block of it makes on every rank.
    ///
    /// An exchange runs attention kernels of its own on shares of the heads and tokens,
    /// so only a method it has a kernel for (`exchange_runs`) can run in it. Under a
    /// schedule every block is reported here: such a method as run inside the exchange,
    /// or as replaced by exact attention with the reason when a rank cannot run it; any
    /// other method as replaced. A required method that would be replaced anywhere in the
    /// pass, in the exchange or in a call a rank makes by itself, refuses the pass before
    /// a block is recorded, so the report never lists blocks of a pass that did not run.
    ///
    /// Without a schedule the exchange follows the sample's one method where it has a
    /// kernel for it and every rank can run it. Where it has the kernel and a rank
    /// cannot, every rank runs exact attention. Where it has none, Ring runs exact
    /// attention and a whole-head call is dispatched as a call outside an exchange is.
    /// What the exchange does with a method it has a kernel for, run it or replace it
    /// with exact attention, is noted for each block in `self.exchanged`, when one is
    /// set, as is a method Ring has no kernel for.
    pub fn for_exchange(
        mut self,
        blocks: usize,
        tokens: usize,
        actual: &'static str,
        calls: &[PassAttention],
    ) -> Result<Self> {
        let declined = |method: Method, own: bool| {
            calls
                .iter()
                .filter(|call| !own || call.site == AttentionSite::Exchange)
                .find_map(|call| call.declines(method, tokens).map(|reason| (call, reason)))
        };
        if let Some(plan) = &self.schedule {
            let requested: Vec<Method> = (0..blocks)
                .map(|block| plan.select(&self, block, tokens).policy)
                .collect();
            let replaced = |method: &Method| *method != Method::AutoExact && !exchange_runs(*method);
            if let Some(block) = requested.iter().position(replaced).filter(|_| plan.require) {
                bail!(
                    "Required {} cannot run with {} at step {}, block {}",
                    requested[block].as_str(),
                    actual,
                    self.step_idx,
                    block
                );
            }
            // A call a rank makes by itself asks for the block's dense method, which is
            // the exchange's wherever a required schedule got this far.
            let asked = requested.iter().position(|method| exchange_runs(*method));
            if let Some(block) = asked.filter(|_| plan.require) {
                if let Some((call, reason)) = declined(requested[block], false) {
                    bail!(
                        "Required {} unavailable in {actual} at step {}, block {block} for the \
                         {:?} attention of rank {}, {}x{} of {tokens} tokens, width {}, \
                         scratch {}: {reason}",
                        requested[block].as_str(),
                        self.step_idx,
                        call.site,
                        call.rank,
                        call.queries,
                        call.keys,
                        call.head_dim,
                        call.scratch
                    );
                }
            }
            let mut methods = vec![Some(Method::AutoExact); blocks];
            for (block, requested) in requested.into_iter().enumerate() {
                if !exchange_runs(requested) {
                    let reason = replaced(&requested)
                        .then_some("Sequence exchange requires its own attention kernel");
                    plan.record(&self, block, requested, actual, reason);
                } else if let Some((_, reason)) = declined(requested, true) {
                    plan.record(&self, block, requested, actual, Some(reason));
                } else {
                    let kernel = Some(requested.as_str());
                    plan.record_kernel(&self, block, requested, actual, kernel, None);
                    methods[block] = Some(requested);
                }
            }
            self.exchange = Some(Arc::new(ExchangePlan { methods }));
            self.site = AttentionSite::Exchange;
            self = self.exact();
        } else {
            let options = self.effective_options();
            let kept_dense = self.is_step_in_active_window();
            let ring = calls.iter().any(|call| call.partial);
            // The sample's own least length for a quantized method, where it sets one.
            let short = (tokens < options.min_tokens as usize)
                .then_some("Sequence is below the quantized attention threshold");
            let settle = |method: Method| {
                let reason = match (method, exchange_runs(method)) {
                    (Method::AutoExact, _) | (_, false) if !ring => return None,
                    (Method::AutoExact, _) => return Some(method),
                    (_, false) => "Sequence exchange requires its own attention kernel",
                    (_, true) => match short.or(declined(method, true).map(|(_, reason)| reason)) {
                        Some(reason) => reason,
                        None => {
                            if let Some(record) = &self.exchanged {
                                record.note(method, actual, None);
                            }
                            return Some(method);
                        }
                    },
                };
                if let Some(record) = &self.exchanged {
                    record.note(method, actual, Some(reason));
                }
                Some(Method::AutoExact)
            };
            let methods = (0..blocks)
                .map(|block| {
                    match kept_dense && block < 64 && (options.dense_blocks_mask >> block) & 1 != 0 {
                        true => self.resolve_fallback_policy(),
                        false => self.resolve_effective_policy(),
                    }
                })
                .map(settle)
                .collect();
            self.exchange = Some(Arc::new(ExchangePlan { methods }));
        }
        Ok(self)
    }
}

/// What this rank runs for the exchange of the block it is in, as `for_exchange`
/// settled it for the pass.
pub fn exchange_attention() -> Result<ExchangeAttention> {
    let ctx = super::current_attention_step_context();
    let Some(plan) = ctx.exchange.as_ref() else {
        return Ok(ExchangeAttention::Unsettled);
    };
    let block = super::current_attention_block_index();
    let method = match block.and_then(|block| plan.methods.get(block)) {
        Some(method) => *method,
        // Outside the blocks the pass was settled for, only a pass that is one method
        // throughout says what to run.
        None => match plan.methods.split_first() {
            Some((first, rest)) if rest.iter().all(|method| method == first) => *first,
            Some(_) => bail!("A sequence exchange ran in block {block:?}, outside the pass's blocks"),
            None => None,
        },
    };
    Ok(match method {
        Some(Method::CkInt8) => ExchangeAttention::CkInt8,
        Some(_) => ExchangeAttention::Exact,
        None => ExchangeAttention::Unsettled,
    })
}

/// Run the INT8 attention `exchange_attention` chose, on BF16 rows: `sq` rows of queries
/// that are not padding, so padding takes no part in the quantization. With `lse` null
/// it is a whole attention, and rows of the output after `sq` are left as they were.
/// Otherwise the output is normalized over the keys given and `lse` takes
/// `b * hq * rows` floats laid out `[batch][head][row]`: the natural log of each row's
/// sum of exp of its scaled scores, which Ring combines partial results by. Rows from
/// `sq` to `rows` are padding, and get a zero output and a zero statistic.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exchange_ck_int8_attn_bf16(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    lse: *mut f32,
    b: usize,
    sq: usize,
    rows: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    stream: *mut c_void,
) -> Result<()> {
    let (mut scratch, mut capacity) = (std::ptr::null_mut(), 0);
    super::dk_get_attention_workspace(&mut scratch, &mut capacity);
    if lse.is_null() {
        ensure!(
            super::try_run_ck_int8_chunked(
                q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s,
                out, o_stride_b, o_stride_s, scratch, capacity, b, sq, skv, hq, hkv, head_dim,
                true, stream,
            ),
            "INT8 attention declined {sq}x{skv}, width {head_dim}, scratch {capacity}"
        );
        return Ok(());
    }
    let launch = super::active_kernel_vtable()
        .dk_ck_int8_partial_attn_bf16
        .context("This backend has no INT8 attention over part of a row's keys")?;
    super::trace::note("dk_ck_int8_partial_attn_bf16");
    let ratio = hq / hkv;
    let needs = |batch, key_heads| {
        ck_int8_partial_scratch_bytes(batch, key_heads * ratio, sq, key_heads, skv, head_dim)
    };
    // The whole call when the scratch holds it, else a batch at a time with as many
    // key heads as fit.
    let (batches, batch, mut key_heads) = match needs(b, hkv) <= capacity {
        true => (1, b, hkv),
        false => (b, 1, hkv),
    };
    while key_heads > 0 && needs(batch, key_heads) > capacity {
        key_heads /= 2;
    }
    ensure!(
        !scratch.is_null() && key_heads > 0,
        "INT8 attention needs {} bytes of scratch for one head of {sq}x{skv}, has {capacity}",
        needs(1, 1)
    );
    for bi in 0..batches {
        for first in (0..hkv).step_by(key_heads) {
            let heads = key_heads.min(hkv - first);
            let (query_head, at) = (first * ratio, |stride: usize, head: usize| {
                (bi * stride + head * head_dim) * 2
            });
            let launched = launch(
                q.byte_add(at(q_stride_b, query_head)),
                q_stride_b as i64,
                q_stride_s as i64,
                k.byte_add(at(k_stride_b, first)),
                k_stride_b as i64,
                k_stride_s as i64,
                v.byte_add(at(v_stride_b, first)),
                v_stride_b as i64,
                v_stride_s as i64,
                out.byte_add(at(o_stride_b, query_head)),
                o_stride_b as i64,
                o_stride_s as i64,
                lse.add((bi * hq + query_head) * rows),
                scratch.cast(),
                batch as i32,
                sq as i32,
                rows as i32,
                skv as i32,
                (heads * ratio) as i32,
                heads as i32,
                head_dim as i32,
                stream,
            );
            ensure!(
                launched == 1,
                "INT8 attention over part of a row's keys {} for {sq}x{skv}, width {head_dim}",
                if launched == 0 { "declined the layout" } else { "failed to launch" }
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_attention_keeps_dense_selection_and_reports_each_site() -> Result<()> {
        use std::sync::Arc;
        dinkster_hal::bind_thread_backend_kind(dinkster_hal::BackendKind::Cpu);
        let _block = crate::AttentionBlockGuard::new(2);
        let run = |ctx: AttentionStepContext| {
            let _step = ctx.install();
            let data = [0u16; 128];
            let q = data.as_ptr().cast();
            let mut out = [0u16; 128];
            unsafe {
                crate::flash_attn_bf16_checked(
                    q,
                    128,
                    128,
                    q,
                    128,
                    128,
                    q,
                    128,
                    128,
                    out.as_mut_ptr().cast(),
                    1,
                    1,
                    1,
                    1,
                    1,
                    128,
                    false,
                    std::ptr::null_mut(),
                )
            }
        };
        let mut ctx = AttentionStepContext::new(Method::AutoExact, 0, 1);
        let plan = Arc::new(AttentionSchedule::parse(r#"{"dense":"auto_exact"}"#)?);
        ctx.schedule = Some(plan.clone());
        for site in [
            AttentionSite::SelfAttention,
            AttentionSite::TextCross,
            AttentionSite::ImageCross,
        ] {
            ctx.site = site;
            run(ctx.clone())?;
        }
        let rows: Vec<serde_json::Value> = serde_json::from_str(&plan.report()?)?;
        assert_eq!(
            rows.iter()
                .map(|r| r["site"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["self", "text_cross", "image_cross"]
        );

        // Only self-attention participates in the exchange, which keeps a method it has
        // a kernel for. Every block of the pass is settled before a rank starts: where a
        // rank cannot run the method, as on this backend, a preferred one is reported
        // replaced and a required one refuses the pass. The rank still runs text locally.
        let own = |partial| PassAttention {
            site: AttentionSite::Exchange,
            rank: 0,
            partial,
            queries: 512,
            keys: 512,
            heads: 1,
            key_heads: 1,
            head_dim: 128,
            scratch: usize::MAX,
        };
        let split = Arc::new(AttentionSchedule::parse(r#"{"dense":"ck_int8"}"#)?);
        let mut rank = AttentionStepContext::new(Method::AutoExact, 0, 1);
        rank.schedule = Some(split.clone());
        let mut rank = rank.for_exchange(3, 512, "ulysses", &[own(false)])?;
        let rows: Vec<serde_json::Value> = serde_json::from_str(&split.report()?)?;
        assert_eq!(rows.len(), 3);
        for (block, row) in rows.iter().enumerate() {
            assert_eq!(row["block"], block);
            assert_eq!(row["site"], "self");
            assert_eq!(row["requested"], "ck_int8");
            assert_eq!(row["actual"], "ulysses");
            assert!(row["reason"].is_string() && row.get("kernel").is_none());
        }
        {
            let _step = rank.clone().install();
            assert_eq!(exchange_attention()?, ExchangeAttention::Exact);
        }
        run(rank.clone())?;
        rank.site = AttentionSite::TextCross;
        run(rank)?;
        let rows: Vec<serde_json::Value> = serde_json::from_str(&split.report()?)?;
        assert_eq!(rows.len(), 4);
        let text = rows.iter().find(|row| row["site"] == "text_cross").unwrap();
        assert_eq!(text["requested"], "ck_int8");
        assert!(text["reason"].is_string());

        let required =
            Arc::new(AttentionSchedule::parse(r#"{"dense":"ck_int8","require":true}"#)?);
        let pass = |calls: &[PassAttention]| {
            let mut rank = AttentionStepContext::new(Method::AutoExact, 0, 1);
            rank.schedule = Some(required.clone());
            rank.for_exchange(3, 512, "ring", calls).map(drop)
        };
        let refused = pass(&[own(true)]).unwrap_err().to_string();
        assert!(refused.contains("Required ck_int8 unavailable in ring at step 0, block 0"), "{refused}");
        // A call a rank makes by itself refuses the pass as the exchange's own does.
        let text = PassAttention { site: AttentionSite::TextCross, keys: 7, ..own(false) };
        let refused = pass(&[text]).unwrap_err().to_string();
        assert!(refused.contains("for the TextCross attention of rank 0, 512x7"), "{refused}");
        assert!(refused.contains("below the quantized attention threshold"), "{refused}");
        assert_eq!(required.report()?, "[]");

        let plan = Arc::new(AttentionSchedule::parse(
            r#"{"dense":"sage2++",
            "sparse":{"method":"sol_sparse","start":0,"end":1000,"min_tokens":1,"tau_milli":1300}}"#,
        )?);
        ctx.schedule = Some(plan.clone());
        run(ctx.clone())?;
        let rows: Vec<serde_json::Value> = serde_json::from_str(&plan.report()?)?;
        assert_eq!(rows[0]["requested"], "sage_int8_fp8");
        assert_eq!(
            rows[0]["reason"],
            "Wan image cross-attention disables Sage attention"
        );
        ctx.schedule = Some(Arc::new(AttentionSchedule::parse(
            r#"{"dense":"sage2++","require":true}"#,
        )?));
        assert!(run(ctx)
            .unwrap_err()
            .to_string()
            .contains("image cross-attention"));
        Ok(())
    }

    #[test]
    fn sparse_exclusions_restore_the_dense_method_for_this_step_and_block() -> Result<()> {
        let plan = AttentionSchedule::parse(
            r#"{
            "dense":"auto_exact", "intervals":[
                {"start":100,"end":900,"method":"sage2++"},
                {"start":150,"end":850,"blocks":[0,75],"method":"ck_int8"}],
            "sparse":{"method":"sol_sparse","start":200,"end":800,"min_tokens":12288,
                      "tau_milli":1300,"dense_blocks":[75]}
        }"#,
        )?;
        let at = |step, block, tokens| {
            plan.select(
                &AttentionStepContext::new(Method::AutoExact, step, 20),
                block,
                tokens,
            )
        };
        assert_eq!(at(1, 1, 12288).policy, Method::AutoExact);
        assert_eq!(at(2, 0, 12288).policy, Method::SageInt8Fp8);
        assert_eq!(at(3, 0, 12288).policy, Method::CkInt8);
        assert_eq!(at(4, 0, 12288).policy, Method::SolSparse);
        assert_eq!(at(4, 0, 12288).fallback_policy, Method::CkInt8);
        assert_eq!(at(4, 1, 12287).policy, Method::SageInt8Fp8);
        assert_eq!(at(15, 75, 12288).policy, Method::CkInt8);
        assert_eq!(at(16, 1, 12288).policy, Method::SageInt8Fp8);
        assert_eq!(at(18, 1, 12288).policy, Method::AutoExact);
        assert!(AttentionSchedule::parse(r#"{"dense":"sol_sparse"}"#).is_err());
        Ok(())
    }

    #[test]
    fn an_exchange_refused_at_a_late_block_records_none_of_its_pass() -> Result<()> {
        for exchange in ["ring", "ulysses"] {
            let plan = std::sync::Arc::new(AttentionSchedule::parse(
                r#"{"dense":"auto_exact", "require":true, "intervals":[
                    {"start":500,"end":1000,"blocks":[2],"method":"sage2++"}]}"#,
            )?);
            let pass = |step| {
                let mut ctx = AttentionStepContext::new(Method::AutoExact, step, 2);
                ctx.schedule = Some(plan.clone());
                ctx.for_exchange(4, 1024, exchange, &[])
            };
            pass(0)?;
            let first_step = plan.report()?;
            let rows: Vec<serde_json::Value> = serde_json::from_str(&first_step)?;
            assert_eq!(rows.len(), 4);
            assert!(rows.iter().all(|row| row["step"] == 0 && row["actual"] == exchange));

            let refused = pass(1).unwrap_err().to_string();
            assert!(refused.contains("at step 1, block 2"), "{refused}");
            assert_eq!(plan.report()?, first_step);
        }
        Ok(())
    }
}
