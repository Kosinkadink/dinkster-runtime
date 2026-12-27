use super::{AttentionOptions, AttentionPrecisionPolicy as Method, AttentionStepContext};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, ffi::c_void, sync::Arc, sync::Mutex};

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
    name: &'static str,
    /// Exact attention, or a method the exchange has a kernel for.
    methods: Vec<Method>,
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
    /// The exchange's own exact call. Without a schedule, a whole-head call follows the
    /// sample's one method as a call outside an exchange does.
    Exact,
    CkInt8,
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
        self.record_at(ctx.step_idx, block, ctx.site, requested, actual, None, reason);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_at(
        &self,
        step: usize,
        block: usize,
        site: AttentionSite,
        requested: Method,
        actual: &'static str,
        kernel: Option<&'static str>,
        reason: Option<&'static str>,
    ) {
        self.dispatches.lock().unwrap().insert(Dispatch {
            step,
            block,
            site,
            requested: requested.as_str(),
            actual,
            kernel,
            reason,
        });
    }
}

impl AttentionStepContext {
    /// Check the whole logical pass before any rank enters a collective. An exchange
    /// runs attention kernels of its own on shares of the heads and tokens, so only a
    /// method it has a kernel for (`exchange_runs`) can run in it. Any other required
    /// method anywhere in the pass refuses it before a block is recorded, so the report
    /// never lists blocks of a pass that did not run; a preferred one is reported as
    /// replaced by exact attention. A block whose method the exchange can run is
    /// reported by the ranks that run it, through `exchange_attention`.
    pub fn for_exchange(
        mut self,
        blocks: usize,
        tokens: usize,
        actual: &'static str,
    ) -> Result<Self> {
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
            for (block, requested) in requested.iter().enumerate() {
                if !exchange_runs(*requested) {
                    let reason = replaced(requested)
                        .then_some("Sequence exchange requires its own attention kernel");
                    plan.record(&self, block, *requested, actual, reason);
                }
            }
            let exact = |method| if exchange_runs(method) { method } else { Method::AutoExact };
            let methods = requested.into_iter().map(exact).collect();
            self.exchange = Some(Arc::new(ExchangePlan { name: actual, methods }));
            self.site = AttentionSite::Exchange;
            self.policy = Method::AutoExact;
            self.options = AttentionOptions::from_policy(self.policy);
        }
        Ok(self)
    }
}

/// Choose what this rank runs for the exchange of the block it is in, and report it
/// when a schedule is set. `partial` is Ring, each of whose calls covers part of a
/// row's keys. `tokens` is the length of the whole sequence; `queries` and `keys` are
/// the most rows one call of the exchange is given.
///
/// Under a schedule the choice was narrowed by `for_exchange`. A preferred method this
/// rank cannot run (device, layout, scratch) is reported as replaced by exact attention
/// with the reason; a required one fails here. Without a schedule there is no report:
/// Ring then follows the sample's one method where it can, as a whole-head call does by
/// itself.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exchange_attention(
    partial: bool,
    is_causal: bool,
    tokens: usize,
    queries: usize,
    keys: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
) -> Result<ExchangeAttention> {
    let ctx = super::current_attention_step_context();
    let block = super::current_attention_block_index();
    let scheduled = ctx
        .exchange
        .as_ref()
        .zip(ctx.schedule.as_ref())
        .zip(block)
        .filter(|_| ctx.site == AttentionSite::Exchange);
    let requested = match scheduled {
        Some(((exchange, _), block)) => {
            exchange.methods.get(block).copied().unwrap_or(Method::AutoExact)
        }
        None if partial && ctx.schedule.is_none() => {
            let dense = ctx.effective_options().dense_blocks_mask;
            let kept_dense = block.is_some_and(|block| block < 64 && (dense >> block) & 1 != 0);
            match kept_dense && ctx.is_step_in_active_window() {
                true => ctx.resolve_fallback_policy(),
                false => ctx.resolve_effective_policy(),
            }
        }
        None => Method::AutoExact,
    };
    if requested != Method::CkInt8 {
        return Ok(ExchangeAttention::Exact);
    }
    let kernels = super::active_kernel_vtable();
    let supported = match partial {
        true => kernels.dk_ck_int8_partial_attn_bf16.is_some(),
        false => kernels.supports_ck_int8_sdpa,
    };
    let (mut scratch, mut capacity) = (std::ptr::null_mut(), 0);
    super::dk_get_attention_workspace(&mut scratch, &mut capacity);
    // The length that decides is the whole sequence's: a rank's share of it is not a
    // shorter attention.
    let unavailable = if tokens < 128 {
        Some("Sequence is below the quantized attention threshold")
    } else if is_causal || hkv == 0 || hq % hkv != 0 || !matches!(head_dim, 64 | 128 | 256) {
        Some("Requested kernel declined this attention layout")
    } else if !supported
        || scratch.is_null()
        || super::ck_int8_sdpa_scratch_bytes(1, hq / hkv, queries, 1, keys, head_dim) > capacity
    {
        Some("Requested kernel unavailable for this device, shape or managed workspace")
    } else {
        None
    };
    let Some(((exchange, plan), block)) = scheduled else {
        return Ok(match unavailable {
            Some(_) => ExchangeAttention::Exact,
            None => ExchangeAttention::CkInt8,
        });
    };
    if let Some(reason) = unavailable.filter(|_| plan.require) {
        bail!(
            "Required {} unavailable in {} at step {}, block {block} for {queries}x{keys} \
             of {tokens} tokens, width {head_dim}, scratch {capacity}: {reason}",
            requested.as_str(),
            exchange.name,
            ctx.step_idx
        );
    }
    let kernel = unavailable.is_none().then_some(requested.as_str());
    let site = AttentionSite::SelfAttention;
    plan.record_at(ctx.step_idx, block, site, requested, exchange.name, kernel, unavailable);
    Ok(match unavailable {
        Some(_) => ExchangeAttention::Exact,
        None => ExchangeAttention::CkInt8,
    })
}

/// Run the INT8 attention `exchange_attention` chose, on BF16 rows. With `lse` null it
/// is a whole attention. Otherwise the output is normalized over the keys given and
/// `lse` takes `b * hq * sq` floats laid out `[batch][head][row]`: the natural log of
/// each row's sum of exp of its scaled scores, which Ring combines partial results by.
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
        super::ck_int8_sdpa_scratch_bytes(batch, key_heads * ratio, sq, key_heads, skv, head_dim)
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
                lse.add((bi * hq + query_head) * sq),
                scratch.cast(),
                batch as i32,
                sq as i32,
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
        // a kernel for. A rank that cannot run it says so, and a required one fails
        // there. The rank still runs text locally.
        let split = Arc::new(AttentionSchedule::parse(r#"{"dense":"ck_int8"}"#)?);
        let mut rank = AttentionStepContext::new(Method::AutoExact, 0, 1);
        rank.schedule = Some(split.clone());
        let mut rank = rank.for_exchange(3, 512, "ulysses")?;
        assert_eq!(split.report()?, "[]");
        let choose = |ctx: &AttentionStepContext, partial| {
            let _step = ctx.clone().install();
            unsafe { exchange_attention(partial, false, 512, 512, 512, 1, 1, 128) }
        };
        assert_eq!(choose(&rank, false)?, ExchangeAttention::Exact);
        run(rank.clone())?;
        rank.site = AttentionSite::TextCross;
        run(rank)?;
        let rows: Vec<serde_json::Value> = serde_json::from_str(&split.report()?)?;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["site"], "self");
        assert_eq!(rows[0]["requested"], "ck_int8");
        assert_eq!(rows[0]["actual"], "ulysses");
        assert!(rows[0]["reason"].is_string() && rows[0].get("kernel").is_none());
        assert_eq!(rows[1]["site"], "text_cross");
        assert_eq!(rows[1]["requested"], "ck_int8");
        assert!(rows[1]["reason"].is_string());

        let required =
            Arc::new(AttentionSchedule::parse(r#"{"dense":"ck_int8","require":true}"#)?);
        let mut rank = AttentionStepContext::new(Method::AutoExact, 0, 1);
        rank.schedule = Some(required.clone());
        let refused = choose(&rank.for_exchange(3, 512, "ring")?, true).unwrap_err().to_string();
        assert!(refused.contains("Required ck_int8 unavailable in ring at step 0, block 2"), "{refused}");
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
                ctx.for_exchange(4, 1024, exchange)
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
