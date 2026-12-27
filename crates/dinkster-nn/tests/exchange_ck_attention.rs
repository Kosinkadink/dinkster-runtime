//! INT8 attention inside a sequence exchange: Ulysses runs it over whole heads and Ring
//! over part of a row's keys at a time, each reporting what it ran.
//!
//! The ranks share one device, so this file is a process of its own with one test.
#![cfg(feature = "cuda")]

use anyhow::Result;
use dinkster_hal::{BackendKind, BackendRegistry, CudaBackend};
use dinkster_kernels::{AttentionPrecisionPolicy, AttentionSchedule, AttentionStepContext, ExchangeRecord};
use dinkster_nn::Usp2dConfig;
use std::sync::Arc;

mod exchange;

use exchange::*;

const HEADS: usize = 4;
const WIDTH: usize = 128;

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
    let backends = (0..5)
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

        // The method named without a schedule, which a sampler that asks is told ran.
        let named = |config: Usp2dConfig| {
            let (out, said) = naming(|| divided(&backends, config, &rows))?;
            let exchange = if config.ring_degree > 1 { "ring" } else { "ulysses" };
            assert_eq!(said, [format!("ck_int8 attention ran in {exchange}")]);
            Ok::<_, anyhow::Error>(out)
        };

        // Each rank of a head split runs whole attention for its heads over the keys
        // one rank holds, in their order. INT8 rounds per head and padding takes no
        // part, so the result is that of one rank.
        for heads in [2, 4] {
            let config = Usp2dConfig::new(heads, 1, false)?;
            let (split, report) = scheduled(REQUIRED, || divided(&backends, config, &rows))?;
            ran(&report, "ulysses");
            assert_eq!(split, int8, "{heads} ranks of whole heads, {tokens} tokens");
            // A sample that names the method without a schedule gets the same.
            assert_eq!(named(config)?, int8, "{heads} ranks, the method named without a schedule");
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
            assert_eq!(named(config)?, split, "{heads} by {ring} ranks, the method named without a schedule");
            // Ranks without peer access pass keys and values through host memory and
            // attend over the same rows.
            if heads == 1 {
                let hosted = config.through_host_memory()?;
                let through = |rows| divided_over(Link::Host, &backends, hosted, rows);
                assert_eq!(through(&rows)?, bf16, "{ring} ranks through host memory");
                let (int8, report) = scheduled(REQUIRED, || through(&rows))?;
                ran(&report, "ring");
                assert_eq!(int8, split, "{ring} ranks through host memory, INT8");
                // Keys and values sent as FP8 arrive the same either way.
                let packed = Usp2dConfig::new(1, ring, true)?;
                let direct = divided(&backends, packed, &rows)?;
                assert_ne!(direct, bf16, "FP8 transfers left the result as it was");
                let hosted = divided_over(Link::Host, &backends, packed.through_host_memory()?, &rows)?;
                assert_eq!(hosted, direct, "{ring} ranks through host memory, FP8 transfers");
                // Ranks without a direct link run nothing they were not asked to run
                // through host memory, and linked ranks do not run that.
                let refused = |link, config| divided_over(link, &backends, config, &rows).unwrap_err().to_string();
                assert!(refused(Link::Host, config).contains("no direct link"), "{}", refused(Link::Host, config));
                assert!(refused(Link::Direct, config.through_host_memory()?).contains("direct links"));
            } else {
                // A head split never runs over buffers in host memory.
                assert!(config.through_host_memory().is_err());
                let refused = divided_over(Link::Host, &backends, config, &rows).unwrap_err();
                assert!(refused.to_string().contains("a head split needs one"), "{refused}");
            }
        }
    }

    // Five ranks on one device have more streams than the driver has queues for work
    // that waits for an event, so two ranks share a queue, where work runs in the order
    // it was queued. A rank that queued a later step's keys behind a meeting would hold
    // back the peer whose keys for the current step that meeting waits for, over direct
    // links as through host memory.
    let rows = Rows::new(5 * 1024);
    let whole = one_rank(&backends[0], &rows)?;
    for (packed, bound) in [(false, 0.01), (true, 0.1)] {
        let config = Usp2dConfig::new(1, 5, packed)?;
        let direct = divided(&backends, config, &rows)?;
        let ring = apart(&direct, &whole);
        assert!(ring < bound, "five ranks, FP8 {packed}: {ring} from one rank");
        let hosted = divided_over(Link::Host, &backends, config.through_host_memory()?, &rows)?;
        assert_eq!(hosted, direct, "five ranks through host memory, FP8 {packed}");
    }

    // Ring weighs what a rank found over part of the keys by the sum of that part's
    // weights, taken before they are rounded to UINT8: the log of it is within 0.01 of
    // the exact one here, where a sum of rounded weights loses the tail beside the large
    // weight and is 0.06 to 0.08 below. 1100 keys are eight full tiles and part of a
    // ninth, 600 are tiles of the other size. Rows of padding take no part and are set
    // to zero.
    for keys in [1100, 600] {
        let rows = Rows::long_tail(keys);
        let (queries, padding) = (130, 2);
        let (statistic, out) = partial(&backends[0], &rows, queries, padding, keys)?;
        let exact = rows.statistic(queries - padding, keys);
        for head in 0..HEADS {
            let found = &statistic[head * queries..][..queries];
            for row in 0..queries - padding {
                let (found, exact) = (found[row], exact[head * (queries - padding) + row]);
                assert!((found - exact).abs() < 0.03, "{keys} keys, head {head}, row {row}: {found}, exact {exact}");
            }
            assert_eq!(found[queries - padding..], [0.0; 2], "{keys} keys, head {head}");
        }
        assert!(out[(queries - padding) * ROW..].iter().all(|&x| x == 0.0), "{keys} keys");
        assert!(out[..(queries - padding) * ROW].iter().any(|&x| x != 1.0));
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
    // Named without a schedule, the method gives way on every rank of either exchange,
    // and a sampler that asks is told.
    for (config, exchange) in [(config, "ring"), (Usp2dConfig::new(2, 1, false)?, "ulysses")] {
        let (out, said) = naming(|| divided(&backends, config, &short))?;
        assert_eq!(out, divided(&backends, config, &short)?, "{exchange}");
        let told = format!(
            "ck_int8 attention gave way to exact attention in {exchange}: Sequence is below \
             the quantized attention threshold"
        );
        assert_eq!(said, [told]);
    }
    // A sample whose passes differ says how many of each, and is not called all INT8:
    // two passes with enough tokens, then one with too few.
    let record = Arc::new(ExchangeRecord::default());
    let mut step = AttentionStepContext::new(AttentionPrecisionPolicy::CkInt8, 0, 1);
    step.exchanged = Some(record.clone());
    let installed = step.install();
    let long = Rows::new(360);
    divided(&backends, config, &long)?;
    divided(&backends, config, &long)?;
    divided(&backends, config, &short)?;
    drop(installed);
    let told = "ck_int8 attention ran in 2 of 3 ring attention calls and gave way to exact \
                attention in the others: Sequence is below the quantized attention threshold";
    assert_eq!(record.said(), [told]);
    Ok(())
}
