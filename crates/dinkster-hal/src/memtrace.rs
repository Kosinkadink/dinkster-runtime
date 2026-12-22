//! The memory trace: with `DK_MEMORY_TRACE=1`, one line on standard error for each decision
//! about where a model's weights are placed, with what the device said at that moment.
//!
//! A line reads `dk-mem <seconds since 1970> <thread> dev<n> [<who>] <what> || dev: ...`.
//! Every amount is in MiB, and `-` stands for an amount that could not be read. The device
//! figures are read straight from the driver, the system and the ledger
//! (`dk_cuda_trace_memory`), without the refreshes that the planner's own readings make, so
//! a traced run decides as an untraced one does. What the planner itself read is in `what`.
//!
//! The device figures:
//! - `spill`: this process's device memory that WDDM moved to shared memory.
//! - `owed`: what holders would be asked to give back at once by this reading: on native
//!   Windows what the process holds beyond its budget or the device, elsewhere the spill.
//!   The lines that speak of a spill, and of how much spilled, act on this figure.
//! - `local`, `nonlocal`: WDDM usage and budget of each segment group.
//! - `cuda_free`, `nvml_free`: free device memory by each source.
//! - `budget`, `alloc`: the backend's budget and what the ledger counts against it;
//!   `ctx` of `alloc` is the charge for what the process holds beside its own mappings,
//!   as of the last hardware probe.
//! - `ours`: this process's usage as the pressure poll counts it.
//! - `room`: what the planner would be told is free if it asked now with this ledger.
//! - `vmm`: bytes in live allocations, and how far they rose above that since a pass that
//!   streams last began.
//! - `kws`: the kernel workspace mapped.
//! - `pool`: bytes the pool holds for weights, weight rings, model workspaces, library
//!   workspaces, exportable and unclassified memory, and spare.
//! - `slack`: the room the pool leaves the driver, learned from refusals.
//! - `whead`: the configured WDDM headroom.
//! - `poll`: the signed deficit at the last pressure poll and the spill owed beside it,
//!   `none` before the first.

use super::*;

/// Whether `DK_MEMORY_TRACE=1` asked for the trace.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DK_MEMORY_TRACE").as_deref() == Ok("1"))
}

/// An amount in MiB, or `-` for one that could not be read.
pub fn mib(bytes: usize) -> String {
    if bytes == usize::MAX {
        "-".into()
    } else {
        format!("{:.1}", bytes as f64 / 1048576.0)
    }
}

/// One line of the trace. `who` names what decided, `what` says what it decided and why.
pub fn emit(be: &CudaBackend, who: std::fmt::Arguments<'_>, what: std::fmt::Arguments<'_>) {
    if !enabled() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    // A line that cannot be written is dropped: the trace never stops the run.
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "dk-mem {now:.3} {:?} dev{} [{who}] {what} || {}",
        std::thread::current().id(),
        be.device_ordinal(),
        device_state(be)
    );
}

/// What the device says about its memory now, as the module describes.
pub fn device_state(be: &CudaBackend) -> String {
    #[allow(unused_mut)]
    let mut v = [usize::MAX; 18];
    #[cfg(dk_has_cuda_hal)]
    if be.kind == BackendKind::Cuda {
        extern "C" {
            fn dk_cuda_trace_memory(ctx: *mut RawCudaCtx, out: *mut usize, n: usize);
        }
        unsafe { dk_cuda_trace_memory(be.raw.as_ptr(), v.as_mut_ptr(), v.len()) };
    }
    if be.kind != BackendKind::Cuda || v[12] == usize::MAX {
        return "dev: no CUDA readings".into();
    }
    let [cuda_free, _cuda_total, nvml_free, local_budget, local_usage, nonlocal_budget, nonlocal_usage, spill, pinned, whead, ours, budget, alloc, ctx, poll_spill, poll_deficit, owed, local_avail] =
        v;
    // `local_avail` is read only on a discrete WDDM adapter, and bounds nothing elsewhere.
    let room = budget
        .saturating_sub(alloc)
        .min(cuda_free.saturating_sub(whead))
        .min(nvml_free.saturating_sub(whead))
        .min(local_avail);
    let live = be.vmm_live.load(Ordering::Relaxed);
    let pool = match be.pool.trace_held() {
        Some((held, spare)) => format!(
            "w={} ring={} ws={} lib={} exp={} unc={} spare={}",
            mib(held[0]),
            mib(held[1]),
            mib(held[2]),
            mib(held[3]),
            mib(held[4]),
            mib(held[5]),
            mib(spare)
        ),
        None => "busy".into(),
    };
    // The poll has no reading until it first runs.
    let poll = if (poll_deficit as i64) < -(1 << 50) {
        "none".to_string()
    } else {
        format!("{:.1}", poll_deficit as i64 as f64 / 1048576.0)
    };
    format!(
        "dev: spill={} owed={} local={}/{} nonlocal={}/{} cuda_free={} nvml_free={} budget={} alloc={} ctx={} ours={} room={} pinned={} vmm={}+{} kws={} pool[{pool}] slack={} whead={} poll[def={} spill={}]",
        mib(spill),
        mib(owed),
        mib(local_usage),
        mib(local_budget),
        mib(nonlocal_usage),
        mib(nonlocal_budget),
        mib(cuda_free),
        mib(nvml_free),
        if budget == usize::MAX { "unlimited".into() } else { mib(budget) },
        mib(alloc),
        mib(ctx),
        mib(ours),
        mib(room),
        mib(pinned),
        mib(live),
        mib(be.vmm_high.load(Ordering::Relaxed).saturating_sub(live)),
        mib(be.kernel_workspace_mapped.load(Ordering::Relaxed)),
        mib(be.pool.trace_slack()),
        mib(whead),
        poll,
        mib(poll_spill),
    )
}
