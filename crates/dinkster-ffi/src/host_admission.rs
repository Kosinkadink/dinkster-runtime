//! Admission of the host memory a call requires. The caller names the weights it is about
//! to run; what they need is worked out here and counted in the process's `HostRamPool`.
use crate::{cstr_to_str, set_err, DkWeightOwners};
use anyhow::{ensure, Result};
use dinkster_hal::{HostRamPool, HostWeightHold, HostWeightOwner, RequiredHostBytes};
use dinkster_models::host_demand::{HostDemand, WeightSpec};
use dinkster_models::minimax_h3::H3ScheduleHold;
use serde::Deserialize;
use std::ffi::c_char;
use std::sync::Arc;

#[derive(Deserialize)]
struct ScheduleSpec {
    steps: usize,
    sampler: String,
}

fn one_rank() -> usize {
    1
}

#[derive(Deserialize)]
struct AdmissionSpec {
    weights: Vec<WeightSpec>,
    #[serde(default = "one_rank")]
    ranks: usize,
    /// Bytes of the caller's own data that the call copies to the host.
    #[serde(default)]
    extra: usize,
    /// The sampling schedule, for weights that read more of their checkpoint for a
    /// schedule they have not run.
    schedule: Option<ScheduleSpec>,
}

/// What a call was admitted with. Until it is released, the copies the admission counted
/// on stay on the host and its required bytes stay out of reach of optional copies.
pub struct DkHostAdmission {
    _weights: Option<HostWeightHold>,
    _factors: HostWeightHold,
    _schedule: Option<H3ScheduleHold>,
    _required: RequiredHostBytes,
}

type Owners = Vec<Arc<dyn HostWeightOwner>>;

fn admit(spec: &AdmissionSpec, owners: Owners, factors: Owners) -> Result<(DkHostAdmission, [usize; 2])> {
    ensure!(
        (1..=dinkster_hal::multigpu::MAX_WORKGROUP_RANKS).contains(&spec.ranks),
        "invalid rank count for host admission"
    );
    let demand = demand_of(spec)?;
    let ranks = spec.ranks;
    let mut factor_hold = HostWeightHold::default();
    let held_factors: usize = factors.iter().map(|owner| factor_hold.protect(owner)).sum();
    let size = demand.persistent(ranks) - held_factors.min(ranks * demand.factors);

    let mut weight_hold = None;
    let mut schedule_hold = None;
    let mut staged = 0;
    let (held, rows) = match &spec.schedule {
        Some(schedule) if demand.schedule.0 > 0 => {
            let kind = dinkster_samplers::SamplerKind::from_name(&schedule.sampler)?;
            let (hold, request) =
                H3ScheduleHold::reserve(owners.into_iter(), schedule.steps, kind, size, demand.schedule.0)?;
            let rows = hold.missing_row_bytes;
            if hold.projection_bytes > 0 {
                staged = demand.schedule.1;
            }
            let missing = request - hold.projection_bytes - rows;
            schedule_hold = Some(hold);
            (size - missing, rows)
        }
        _ => {
            let mut hold = HostWeightHold::default();
            let held = owners.iter().map(|owner| hold.protect(owner)).sum();
            weight_hold = Some(hold);
            (held, 0)
        }
    };
    let (needed, counts_on_copies) = demand.required(ranks, held, held_factors, rows);
    if !counts_on_copies {
        // Copies the figure does not count on may give way to it.
        weight_hold = None;
    }
    let required = needed + staged + spec.extra;
    let admission = DkHostAdmission {
        _weights: weight_hold,
        _factors: factor_hold,
        _schedule: schedule_hold,
        _required: HostRamPool::global().admit_required(required),
    };
    Ok((admission, [required, demand.persistent(ranks)]))
}

fn demand_of(spec: &AdmissionSpec) -> Result<HostDemand> {
    let mut demand = HostDemand::default();
    for weights in &spec.weights {
        demand = demand.beside(weights.demand()?);
    }
    Ok(demand)
}

unsafe fn live_owners(groups: *const *const DkWeightOwners, count: usize) -> Owners {
    if groups.is_null() {
        return Vec::new();
    }
    std::slice::from_raw_parts(groups, count)
        .iter()
        .flat_map(|&group| (*group).0.iter())
        .filter_map(std::sync::Weak::upgrade)
        .collect()
}

/// Admits the host memory a call requires and returns the admission, or null with the
/// error set. `spec` is JSON: `weights`, a list of objects with a `kind`, a checkpoint
/// `path` and what that kind needs to know of the call; `ranks`, the devices that run it;
/// `extra`, bytes of the caller's data the call copies to the host; and `schedule`, an
/// object with the sampler's `steps` and `sampler` name when the call samples.
/// `owners` are the weights of the models that are already loaded and `factors` their
/// ranks' adapter factors.
///
/// Writes `[required, persistent]` to `out`: the host bytes the call must be able to
/// allocate, and the bytes its weights occupy with nothing on a device. Copies the first
/// figure counts on are kept until `dk_host_admission_release`, and no optional host copy
/// is made into the room the admission was given.
#[no_mangle]
pub unsafe extern "C" fn dk_host_admit(
    spec: *const c_char,
    owners: *const *const DkWeightOwners,
    count: usize,
    factors: *const *const DkWeightOwners,
    factor_count: usize,
    out: &mut [usize; 2],
) -> *mut DkHostAdmission {
    let result = cstr_to_str(spec)
        .and_then(|json| Ok(serde_json::from_str::<AdmissionSpec>(json)?))
        .and_then(|spec| admit(&spec, live_owners(owners, count), live_owners(factors, factor_count)));
    match result {
        Ok((admission, sizes)) => {
            *out = sizes;
            Box::into_raw(Box::new(admission))
        }
        Err(err) => {
            set_err(&err);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_host_admission_release(admission: *mut DkHostAdmission) {
    if !admission.is_null() {
        drop(Box::from_raw(admission));
    }
}

/// Writes the host layout of the weights `spec` names, as `dk_host_admit` reads it from
/// their checkpoints, without admitting anything: `[total, streamed, largest, per_rank,
/// factors, transient, schedule_total, schedule_largest]`, the fields of `HostDemand`.
/// Returns `0`, or `-1` with the error set.
#[no_mangle]
pub unsafe extern "C" fn dk_host_demand(spec: *const c_char, out: &mut [usize; 8]) -> i32 {
    let result = cstr_to_str(spec)
        .and_then(|json| Ok(serde_json::from_str::<AdmissionSpec>(json)?))
        .and_then(|spec| demand_of(&spec));
    match result {
        Ok(demand) => {
            *out = [
                demand.total,
                demand.streamed,
                demand.largest,
                demand.per_rank,
                demand.factors,
                demand.transient,
                demand.schedule.0,
                demand.schedule.1,
            ];
            0
        }
        Err(err) => {
            set_err(&err);
            -1
        }
    }
}
