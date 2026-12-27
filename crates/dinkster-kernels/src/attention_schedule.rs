use super::{AttentionOptions, AttentionPrecisionPolicy as Method, AttentionStepContext};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Mutex};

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
    reason: Option<&'static str>,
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
        self.dispatches.lock().unwrap().insert(Dispatch {
            step: ctx.step_idx,
            block,
            site: ctx.site,
            requested: requested.as_str(),
            actual,
            reason,
        });
    }
}

impl AttentionStepContext {
    /// Check the whole logical pass before any rank enters a collective. Local
    /// kernels cannot consume a partial ring or padded rank-local token layout.
    /// A required method anywhere in the pass refuses it before a block is
    /// recorded, so the report never lists blocks of a pass that did not run.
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
            let replaced = |method: &Method| *method != Method::AutoExact;
            if let Some(block) = requested.iter().position(replaced).filter(|_| plan.require) {
                bail!(
                    "Required {} cannot run with {} at step {}, block {}",
                    requested[block].as_str(),
                    actual,
                    self.step_idx,
                    block
                );
            }
            for (block, requested) in requested.into_iter().enumerate() {
                let reason = replaced(&requested)
                    .then_some("Sequence exchange requires its own attention kernel");
                plan.record(&self, block, requested, actual, reason);
            }
            self.site = AttentionSite::Exchange;
            self.policy = Method::AutoExact;
            self.options = AttentionOptions::from_policy(self.policy);
        }
        Ok(self)
    }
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

        // Only self-attention participates in the exchange. The rank still runs text locally.
        let split = Arc::new(AttentionSchedule::parse(r#"{"dense":"ck_int8"}"#)?);
        let mut rank = AttentionStepContext::new(Method::AutoExact, 0, 1);
        rank.schedule = Some(split.clone());
        let mut rank = rank.for_exchange(3, 512, "ulysses")?;
        run(rank.clone())?;
        rank.site = AttentionSite::TextCross;
        run(rank)?;
        let rows: Vec<serde_json::Value> = serde_json::from_str(&split.report()?)?;
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[2]["actual"], "ulysses");
        assert_eq!(rows[3]["site"], "text_cross");
        assert_eq!(rows[3]["requested"], "ck_int8");
        assert!(rows[3]["reason"].is_string());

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
