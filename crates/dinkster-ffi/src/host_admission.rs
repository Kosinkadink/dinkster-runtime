//! Admission of the host memory a call requires. The caller names the weights it is about
//! to run; what they need is worked out here and counted in the process's `HostRamPool`.
use crate::{cstr_to_str, set_err, DkWeightOwners};
use anyhow::{ensure, Result};
use dinkster_hal::{HostRamPool, HostWeightHold, HostWeightOwner, RequiredHostBytes};
use dinkster_models::host_demand::{HostDemand, WeightSpec};
use dinkster_models::minimax_h3::H3ScheduleHold;
use serde::Deserialize;
use std::ffi::c_char;
use std::sync::{Arc, Mutex, Weak};

#[derive(Deserialize)]
struct ScheduleSpec {
    steps: usize,
    sampler: String,
}

fn one_rank() -> usize {
    1
}

#[derive(Deserialize)]
pub(crate) struct AdmissionSpec {
    pub(crate) weights: Vec<WeightSpec>,
    #[serde(default = "one_rank")]
    pub(crate) ranks: usize,
    /// Bytes of the caller's own data that the call copies to the host.
    #[serde(default)]
    extra: usize,
    /// The sampling schedule, for weights that read more of their checkpoint for a
    /// schedule they have not run.
    schedule: Option<ScheduleSpec>,
}

/// What a call was admitted with. Until it is released, the copies the admission counted
/// on stay on the host and the bytes it has yet to allocate stay out of reach of optional
/// copies.
pub struct DkHostAdmission {
    _weights: Option<HostWeightHold>,
    _factors: HostWeightHold,
    schedule: Option<H3ScheduleHold>,
    required: RequiredHostBytes,
    kept: Mutex<Kept>,
}

/// The admitted bytes that stay with the call's weights once they are allocated, and what
/// those weights held when they were last looked at.
struct Kept {
    uncounted: usize,
    seen: Vec<(Weak<dyn HostWeightOwner>, usize)>,
}

impl DkHostAdmission {
    /// Stops counting what `owners` have come to hold since the call was admitted. The
    /// blocks a rank packs and the call's own buffers come and go, and stay counted. A
    /// schedule admitted before its model was loaded reserves its rows on the model's
    /// row bank here.
    pub(crate) fn loaded(&self, owners: &Owners) -> usize {
        if let Some(schedule) = &self.schedule {
            schedule.loaded(owners);
        }
        let mut kept = self.kept.lock().unwrap();
        let mut grown = 0;
        for owner in owners {
            let held = owner.held_host_bytes();
            let at = Arc::as_ptr(owner).cast::<()>();
            match kept.seen.iter_mut().find(|(seen, _)| seen.as_ptr().cast::<()>() == at) {
                Some((_, before)) => {
                    grown += held.saturating_sub(*before);
                    *before = held.max(*before);
                }
                None => {
                    grown += held;
                    kept.seen.push((Arc::downgrade(owner), held));
                }
            }
        }
        let allocated = grown.min(kept.uncounted);
        kept.uncounted -= allocated;
        self.required.note_allocated(allocated);
        self.required.bytes()
    }
}

pub(crate) type Owners = Vec<Arc<dyn HostWeightOwner>>;

pub(crate) fn admit(spec: &AdmissionSpec, owners: Owners, factors: Owners) -> Result<(DkHostAdmission, [usize; 2])> {
    ensure!(
        (1..=dinkster_hal::multigpu::MAX_WORKGROUP_RANKS).contains(&spec.ranks),
        "invalid rank count for host admission"
    );
    admit_demand(&demand_of(spec)?, spec.ranks, spec.extra, spec.schedule.as_ref(), owners, factors)
}

/// Admits `ranks` running weights of `demand` beside `extra` bytes of the caller's data.
fn admit_demand(
    demand: &HostDemand,
    ranks: usize,
    extra: usize,
    schedule: Option<&ScheduleSpec>,
    owners: Owners,
    factors: Owners,
) -> Result<(DkHostAdmission, [usize; 2])> {
    // A copy the system has paged out is not one the call can count on: it goes before
    // the copies are counted and held, and is packed again from its checkpoint.
    HostRamPool::global().give_up_paged_out();
    let seen = owners
        .iter()
        .chain(&factors)
        .map(|owner| (Arc::downgrade(owner), owner.held_host_bytes()))
        .collect();
    let mut factor_hold = HostWeightHold::default();
    let held_factors: usize = factors.iter().map(|owner| factor_hold.protect(owner)).sum();
    let size = demand.persistent(ranks) - held_factors.min(ranks * demand.factors);

    let mut weight_hold = None;
    let mut schedule_hold = None;
    let mut staged = 0;
    let (held, rows) = match schedule {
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
        // Copies the figure does not count on may give way to it. The rows a schedule
        // was credited with stay.
        weight_hold = None;
        if let Some(hold) = &mut schedule_hold {
            hold.release_weights();
        }
    }
    let required = needed + staged + extra;
    let packing = if counts_on_copies { 0 } else { ranks * demand.largest };
    let admission = DkHostAdmission {
        _weights: weight_hold,
        _factors: factor_hold,
        schedule: schedule_hold,
        required: HostRamPool::global().admit_required(required),
        kept: Mutex::new(Kept { uncounted: needed - demand.transient - packing, seen }),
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

pub(crate) unsafe fn live_owners(groups: *const *const DkWeightOwners, count: usize) -> Owners {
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

/// Says that the weights in `owners` are loaded. What they have come to hold since the
/// call was admitted is held now, and stops counting as bytes the call has yet to
/// allocate, so optional copies are not kept out of room the call no longer needs.
/// Returns the bytes the admission still counts.
#[no_mangle]
pub unsafe extern "C" fn dk_host_admission_loaded(
    admission: &DkHostAdmission,
    owners: *const *const DkWeightOwners,
    count: usize,
) -> usize {
    admission.loaded(&live_owners(owners, count))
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

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_nn::shared_host::SharedHostWeights;
    use std::sync::atomic::Ordering;

    const MIB: usize = 1 << 20;

    fn load(host: &SharedHostWeights, block: usize) {
        let buffer = dinkster_hal::PinnedHostBuffer::alloc_huge_unpinned(4 * MIB).unwrap();
        host.set_host_block(block, 4 * MIB, buffer);
    }

    /// Copies the admitted figure does not count on are left free to give way, whether
    /// or not the call samples. Copies it counts on are held until the call is released.
    #[test]
    fn an_admission_holds_only_the_copies_its_figure_counts_on() {
        let _device = dinkster_hal::device_test_guard();
        let schedule = ScheduleSpec { steps: 1, sampler: "res_multistep".into() };
        // The holds on a model with one 4 MiB block on the host while a call is admitted.
        let holds_during = |demand: HostDemand, schedule: Option<&ScheduleSpec>| {
            let host = SharedHostWeights::new(&[4 * MIB]);
            load(&host, 0);
            let owner: Arc<dyn HostWeightOwner> = host.clone();
            let (admission, _) =
                admit_demand(&demand, 1, 0, schedule, vec![owner.clone()], Vec::new()).unwrap();
            let holds = owner.admission_holds().load(Ordering::Acquire);
            drop(admission);
            assert_eq!(owner.admission_holds().load(Ordering::Acquire), 0);
            holds
        };
        for sampled in [false, true] {
            let schedule = sampled.then_some(&schedule);
            let demand = |total, streamed, largest| HostDemand {
                total,
                streamed,
                largest,
                schedule: if sampled { (2 * MIB, MIB) } else { (0, 0) },
                ..Default::default()
            };
            // 96 of 100 MiB are missing and read a block at a time: no copy is counted on.
            let streaming = demand(100 * MIB, 96 * MIB, 8 * MIB);
            assert_eq!(holds_during(streaming, schedule), 0, "sampled: {sampled}");
            // Half of 8 MiB is on the host, and the call needs no more than the other half.
            let warm = demand(8 * MIB, 4 * MIB, 4 * MIB);
            assert_eq!(holds_during(warm, schedule), 1, "sampled: {sampled}");
        }
    }

    #[test]
    fn host_admission_stops_counting_what_its_weights_have_come_to_hold() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        let before = pool.required_bytes();
        let host = SharedHostWeights::new(&[4 * MIB, 4 * MIB]);
        load(&host, 0);
        let owners: Owners = vec![host.clone()];
        // Ten were admitted, six of which stay with the weights once allocated.
        let admission = DkHostAdmission {
            _weights: None,
            _factors: HostWeightHold::default(),
            schedule: None,
            required: pool.admit_required(10 * MIB),
            kept: Mutex::new(Kept {
                uncounted: 6 * MIB,
                seen: vec![(Arc::downgrade(&owners[0]), 4 * MIB)],
            }),
        };
        assert_eq!(admission.loaded(&owners), 10 * MIB, "a copy the admission counted on was taken off it");

        load(&host, 1);
        assert_eq!(admission.loaded(&owners), 6 * MIB);
        assert_eq!(admission.loaded(&owners), 6 * MIB, "the same bytes were taken off twice");

        // Weights loaded after the admission count in full, up to what stays with them.
        let late = SharedHostWeights::new(&[4 * MIB]);
        load(&late, 0);
        assert_eq!(admission.loaded(&vec![late.clone() as Arc<dyn HostWeightOwner>]), 4 * MIB);
        assert_eq!(pool.required_bytes(), before + 4 * MIB);
        drop(admission);
        assert_eq!(pool.required_bytes(), before);
    }
}
