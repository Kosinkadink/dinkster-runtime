//! INT8 attention inside a head split and a Ring whose heads are 256 wide. Its kernels
//! need more shared memory than a device gives a kernel unasked, and the ranks ask for
//! it at the same time, from threads of their own, the first time each kernel is
//! launched.
//!
//! The ranks share one device, so this file is a process of its own with one test.
#![cfg(feature = "cuda")]

use anyhow::Result;
use dinkster_hal::{BackendKind, BackendRegistry, CudaBackend};
use dinkster_nn::Usp2dConfig;

mod exchange;

use exchange::*;

const HEADS: usize = 2;
const WIDTH: usize = 256;

#[test]
fn ranks_that_first_launch_wide_int8_attention_together_run_it() -> Result<()> {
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
    const REQUIRED: &str = r#"{"dense":"ck_int8","require":true}"#;

    // The two ranks of a head split each run whole attention for one head, over 360 keys
    // in tiles of 64 and over 2304 in tiles of 128, before one rank has launched either
    // kernel. The result is that of one rank.
    for tokens in [360, 2304] {
        let rows = Rows::new(tokens);
        let config = Usp2dConfig::new(2, 1, false)?;
        let (split, report) = scheduled(REQUIRED, || divided(&backends, config, &rows))?;
        assert_eq!(report.len(), 1, "{report:?}");
        assert_eq!((&report[0]["actual"], &report[0]["kernel"]), (&"ulysses".into(), &"ck_int8".into()));
        let (int8, _) = scheduled(REQUIRED, || one_rank(&backends[0], &rows))?;
        assert_eq!(split, int8, "two ranks of whole heads, {tokens} tokens");
    }

    // A rank attends over 180 keys at a ring step in tiles of 64 keys, and over 1152 in
    // tiles of 128: another kernel, which asks for its memory by itself. Ring runs
    // before anything else has launched either.
    for (ranks, tokens) in [(4, 720), (2, 2304)] {
        let rows = Rows::new(tokens);
        let config = Usp2dConfig::new(1, ranks, false)?;
        let (split, report) = scheduled(REQUIRED, || divided(&backends, config, &rows))?;
        assert_eq!(report.len(), 1, "{report:?}");
        assert_eq!((&report[0]["actual"], &report[0]["kernel"]), (&"ring".into(), &"ck_int8".into()));

        // Exact attention on one rank is the reference: Ring with INT8 is as near to it
        // as INT8 on one rank is.
        let exact = one_rank(&backends[0], &rows)?;
        let (int8, _) = scheduled(REQUIRED, || one_rank(&backends[0], &rows))?;
        let (rounding, ring) = (apart(&int8, &exact), apart(&split, &exact));
        assert!(rounding > 0.002 && rounding < 0.08, "INT8 on one rank is {rounding} from exact");
        assert!(ring < 1.5 * rounding, "{ranks} ranks, {tokens} tokens: {ring} from exact, one rank {rounding}");
    }
    Ok(())
}
