//! Admission of the host memory a call requires. The caller names the weights it is about
//! to run; what they need is worked out here and counted in the process's `HostRamPool`.
use crate::{cstr_to_str, set_err, DkWeightOwners};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{HostRamPool, HostWeightHold, HostWeightOwner, RequiredHostBytes};
use dinkster_models::host_demand::{ComputedDemand, HostDemand, SampleSchedule, WeightSpec};
use dinkster_models::unified::ConditioningBuffer;
use dinkster_nn::computed_store::{ComputedReservation, ComputedStore};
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

fn stored_as_f32() -> String {
    "F32".to_string()
}

/// One conditioning input of a sampling call, as its caller holds it: the bytes it is
/// stored in, or the shape of its tensor when it is one in memory, and the type of its
/// elements.
#[derive(Deserialize)]
struct StreamSpec {
    storage_bytes: Option<usize>,
    shape: Option<Vec<usize>>,
    /// `F64`, `F32`, `F16` or `BF16`.
    #[serde(default = "stored_as_f32")]
    dtype: String,
}

impl StreamSpec {
    /// Host bytes of the copy a sampler makes of the stream.
    fn copied_bytes(&self) -> Result<usize> {
        let stored = match self.dtype.as_str() {
            "F64" => 8,
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => bail!("Conditioning cannot be stored as {other}"),
        };
        let elements = match (self.storage_bytes, &self.shape) {
            (Some(bytes), None) => bytes.div_ceil(stored),
            (None, Some(shape)) => shape
                .iter()
                .try_fold(1usize, |elements, &n| elements.checked_mul(n))
                .context("Invalid conditioning shape")?,
            _ => bail!("Expected the stored bytes of a conditioning stream or its shape"),
        };
        // No buffer holds more than this many values.
        ensure!(elements <= isize::MAX as usize / size_of::<f32>(), "Invalid conditioning size");
        Ok(ConditioningBuffer::host_bytes(elements))
    }
}

/// The conditioning a sampling call is given.
#[derive(Deserialize)]
struct ConditioningSpec {
    cfg: f32,
    positive: StreamSpec,
    negative: Option<StreamSpec>,
}

impl ConditioningSpec {
    /// Host bytes of the copies the sampler makes: one of each stream it runs, shared by
    /// every device.
    fn copied_bytes(&self) -> Result<usize> {
        let mut bytes = self.positive.copied_bytes()?;
        if crate::sampling::runs_negative(self.cfg) {
            let negative = self.negative.as_ref().context("CFG requires negative conditioning")?;
            bytes += negative.copied_bytes()?;
        }
        Ok(bytes)
    }
}

#[derive(Deserialize)]
pub(crate) struct AdmissionSpec {
    pub(crate) weights: Vec<WeightSpec>,
    #[serde(default = "one_rank")]
    pub(crate) ranks: usize,
    /// Bytes of the caller's own data that the call copies to the host.
    #[serde(default)]
    extra: usize,
    /// The conditioning the call samples with. What the sampler's copies of it come to
    /// is worked out here and counted beside `extra`.
    conditioning: Option<ConditioningSpec>,
    /// The sampling schedule, for weights that compute rows from their checkpoint for a
    /// schedule they have not run.
    schedule: Option<ScheduleSpec>,
}

/// What a call was admitted with. Until it is released, the copies the admission counted
/// on stay on the host, the computed rows the call will ask for stay in their stores, and
/// the bytes it has yet to allocate stay out of reach of optional copies.
pub struct DkHostAdmission {
    _weights: Option<HostWeightHold>,
    _factors: HostWeightHold,
    computed: Vec<(ComputedDemand, ComputedReservation)>,
    required: Arc<RequiredHostBytes>,
    kept: Mutex<Kept>,
}

/// The admitted bytes that stay with the call's weights once they are allocated, and what
/// those weights held when they were last looked at.
struct Kept {
    uncounted: usize,
    seen: Vec<(Weak<dyn HostWeightOwner>, usize)>,
}

/// The store among `owners` that keeps the rows of `rows`.
fn store_of<'a>(owners: &'a Owners, rows: &ComputedDemand) -> Option<&'a Arc<dyn HostWeightOwner>> {
    let keeps = |store: &ComputedStore| store.is_for(rows.kind, &rows.source);
    owners.iter().find(|owner| ComputedStore::of(&***owner).is_some_and(keeps))
}

impl DkHostAdmission {
    /// Stops counting what `owners` have come to hold since the call was admitted. The
    /// blocks a rank packs and the call's own buffers come and go, and stay counted.
    /// Computed rows that were admitted before their model was loaded are reserved on
    /// the model's store here; their bytes stop counting as the store allocates them.
    pub(crate) fn loaded(&self, owners: &Owners) -> usize {
        for (rows, reservation) in &self.computed {
            if let Some(store) = store_of(owners, rows) {
                // A store of rows of another size reserves nothing: the call's rows stay
                // counted as it was admitted, and the store asks the pool for its own.
                let _ = reservation.attach(store);
            }
        }
        let mut kept = self.kept.lock().unwrap();
        let mut grown = 0;
        for owner in owners.iter().filter(|owner| ComputedStore::of(&***owner).is_none()) {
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
    let conditioning = match &spec.conditioning {
        Some(conditioning) => conditioning.copied_bytes()?,
        None => 0,
    };
    let copied = spec.extra.checked_add(conditioning).context("Invalid size of the caller's data")?;
    admit_demand(&demand_of(spec)?, spec.ranks, copied, owners, factors)
}

/// Admits `ranks` running weights of `demand` beside `extra` bytes of the caller's data.
fn admit_demand(
    demand: &HostDemand,
    ranks: usize,
    extra: usize,
    owners: Owners,
    factors: Owners,
) -> Result<(DkHostAdmission, [usize; 2])> {
    // A copy the system has paged out is not one the call can count on: it goes before
    // the copies are counted and held, and is packed again from its checkpoint.
    HostRamPool::global().give_up_paged_out();
    // A store's rows are no part of the weights' size: they are credited row by row to
    // the call that asks for them, and never as weight copies.
    let (stores, owners): (Owners, Owners) =
        owners.into_iter().partition(|owner| ComputedStore::of(&**owner).is_some());
    let seen = owners
        .iter()
        .chain(&factors)
        .map(|owner| (Arc::downgrade(owner), owner.held_host_bytes()))
        .collect();
    let mut factor_hold = HostWeightHold::default();
    let held_factors: usize = factors.iter().map(|owner| factor_hold.protect(owner)).sum();
    let mut weight_hold = HostWeightHold::default();
    let held: usize = owners.iter().map(|owner| weight_hold.protect(owner)).sum();

    // The rows the call will ask for are reserved on the store that has them. With no
    // such store the model is not loaded yet: every row is counted, and `loaded` reserves
    // them once it is. Rows no store has are computed from checkpoint bytes that are read
    // one staging at a time.
    let mut computed = Vec::new();
    let (mut rows, mut staged) = (0, 0);
    for wanted in demand.computed.iter().filter(|wanted| !wanted.keys.is_empty()) {
        let reservation = ComputedReservation::new(&wanted.keys, wanted.row_bytes);
        if let Some(store) = store_of(&stores, wanted) {
            reservation.attach(store)?;
        }
        let missing = reservation.missing_bytes();
        if missing > 0 {
            rows += missing;
            staged = staged.max(wanted.staging.1);
        }
        computed.push((wanted.clone(), reservation));
    }

    let (needed, counts_on_copies) = demand.required(ranks, held, held_factors, rows);
    // Copies the figure does not count on may give way to it. The rows stay reserved.
    let weight_hold = counts_on_copies.then_some(weight_hold);
    let required = needed + staged + extra;
    let packing = if counts_on_copies { 0 } else { ranks * demand.largest };
    let admitted = Arc::new(HostRamPool::global().admit_required(required));
    for (_, reservation) in &computed {
        reservation.fund(&admitted);
    }
    let admission = DkHostAdmission {
        _weights: weight_hold,
        _factors: factor_hold,
        computed,
        required: admitted,
        kept: Mutex::new(Kept { uncounted: needed - demand.transient - packing - rows, seen }),
    };
    Ok((admission, [required, demand.persistent(ranks)]))
}

fn demand_of(spec: &AdmissionSpec) -> Result<HostDemand> {
    let schedule = spec.schedule.as_ref();
    let schedule = schedule.map(|named| SampleSchedule { steps: named.steps, sampler: &named.sampler });
    let mut demand = HostDemand::default();
    for weights in &spec.weights {
        demand = demand.beside(weights.demand(schedule)?);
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
/// `extra`, bytes of the caller's data the call copies to the host; `schedule`, an
/// object with the sampler's `steps` and `sampler` name when the call samples; and
/// `conditioning`, an object with the call's `cfg` and its `positive` and `negative`
/// streams. A stream is an object with the `storage_bytes` it is stored in, or the
/// `shape` of its tensor, and the `dtype` of its elements (`F32` unless given). The bytes
/// of the copies the sampler makes of the streams it runs are counted here and are no
/// part of `extra`.
/// `owners` are the weights of the models that are already loaded and `factors` their
/// ranks' adapter factors.
///
/// Writes `[required, persistent]` to `out`: the host bytes the call must be able to
/// allocate, and the bytes its weights occupy with nothing on a device. Copies the first
/// figure counts on, and the computed rows the call will ask for, are kept until
/// `dk_host_admission_release`, and no optional host copy is made into the room the
/// admission was given.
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
/// factors, transient, schedule_total, schedule_largest]`, the fields of `HostDemand`
/// and, as the last two, the checkpoint bytes read once to compute rows for a schedule
/// (`HostDemand::staging`). Returns `0`, or `-1` with the error set.
#[no_mangle]
pub unsafe extern "C" fn dk_host_demand(spec: *const c_char, out: &mut [usize; 8]) -> i32 {
    let result = cstr_to_str(spec)
        .and_then(|json| Ok(serde_json::from_str::<AdmissionSpec>(json)?))
        .and_then(|spec| demand_of(&spec));
    match result {
        Ok(demand) => {
            let staging = demand.staging();
            *out = [
                demand.total,
                demand.streamed,
                demand.largest,
                demand.per_rank,
                demand.factors,
                demand.transient,
                staging.0,
                staging.1,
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
    use dinkster_hal::HostRamReclaimer;
    use dinkster_nn::computed_store::ComputedRow;
    use dinkster_nn::shared_host::{DiskSourceStamp, SharedHostWeights};
    use std::sync::atomic::Ordering;

    const MIB: usize = 1 << 20;
    const ROW_LEN: usize = 1024;
    const ROW: usize = ROW_LEN * size_of::<f32>();

    fn load(host: &SharedHostWeights, block: usize) {
        let buffer = dinkster_hal::PinnedHostBuffer::alloc_huge_unpinned(4 * MIB).unwrap();
        host.set_host_block(block, 4 * MIB, buffer);
    }

    /// A store of this test's own, and what a call that will ask it for `keys` demands:
    /// the rows, and 1 MiB at a time of the 3 MiB they are computed from.
    fn rows(kind: &'static str, keys: &[u64]) -> (Arc<ComputedStore>, ComputedDemand) {
        let file = std::env::current_exe().unwrap();
        let store = ComputedStore::shared(kind, &file, ROW_LEN, 1).unwrap();
        let demand = ComputedDemand {
            kind,
            source: DiskSourceStamp::capture(&file).unwrap(),
            keys: keys.to_vec(),
            row_bytes: ROW,
            staging: (3 * MIB, MIB),
        };
        (store, demand)
    }

    fn fill(keys: &[u64], rows: &mut [ComputedRow]) -> Result<()> {
        for (key, row) in keys.iter().zip(rows) {
            row[0] = *key as f32;
        }
        Ok(())
    }

    /// The process's pool, taken in turn and told that memory is plentiful, so that only
    /// what a test does moves a copy.
    struct PlentifulPool(&'static HostRamPool, #[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl PlentifulPool {
        fn take() -> Self {
            let turn = dinkster_hal::device_test_guard();
            HostRamPool::global().set_high_ram(true);
            Self(HostRamPool::global(), turn)
        }
    }

    impl Drop for PlentifulPool {
        fn drop(&mut self) {
            self.0.set_high_ram(false);
        }
    }

    /// Copies the admitted figure does not count on are left free to give way, whether
    /// or not the call samples. Copies it counts on are held until the call is released.
    #[test]
    fn an_admission_holds_only_the_copies_its_figure_counts_on() {
        let _device = dinkster_hal::device_test_guard();
        // The rows of a model that samples and is not loaded yet.
        let (_, sampled_rows) = rows("rows beside held copies", &[10, 20]);
        // The holds on a model with one 4 MiB block on the host while a call is admitted.
        let holds_during = |demand: HostDemand| {
            let host = SharedHostWeights::new(&[4 * MIB]);
            load(&host, 0);
            let owner: Arc<dyn HostWeightOwner> = host.clone();
            let (admission, _) = admit_demand(&demand, 1, 0, vec![owner.clone()], Vec::new()).unwrap();
            let holds = owner.admission_holds().load(Ordering::Acquire);
            drop(admission);
            assert_eq!(owner.admission_holds().load(Ordering::Acquire), 0);
            holds
        };
        for sampled in [false, true] {
            let demand = |total, streamed, largest| HostDemand {
                total,
                streamed,
                largest,
                computed: if sampled { vec![sampled_rows.clone()] } else { Vec::new() },
                ..Default::default()
            };
            // 96 of 100 MiB are missing and read a block at a time: no copy is counted on.
            let streaming = demand(100 * MIB, 96 * MIB, 8 * MIB);
            assert_eq!(holds_during(streaming), 0, "sampled: {sampled}");
            // Half of 8 MiB is on the host, and the call needs no more than the other half.
            let warm = demand(8 * MIB, 4 * MIB, 4 * MIB);
            assert_eq!(holds_during(warm), 1, "sampled: {sampled}");
        }
    }

    /// What a call with no weights is admitted with: the copies of its own data.
    fn admitted_copies(call: &str) -> Result<usize> {
        let spec: AdmissionSpec = serde_json::from_str(&format!(r#"{{"weights": [], {call}}}"#))?;
        let (_admission, [required, _]) = admit(&spec, Vec::new(), Vec::new())?;
        Ok(required)
    }

    #[test]
    fn an_admission_counts_the_copies_a_sampler_makes_of_the_conditioning_it_runs() -> Result<()> {
        let pool = PlentifulPool::take();
        let before = (pool.0.held_bytes(), pool.0.required_bytes());
        // A sampler holds each of 5 values as an `f32`, however they are stored.
        for stored in [r#""storage_bytes": 20"#, r#""storage_bytes": 10, "dtype": "BF16""#,
            r#""shape": [1, 5], "dtype": "F16""#, r#""storage_bytes": 40, "dtype": "F64""#]
        {
            let call = format!(r#""conditioning": {{"cfg": 1.0, "positive": {{{stored}}}}}"#);
            assert_eq!(admitted_copies(&call)?, 20, "{stored}");
        }
        let held = dinkster_models::unified::DiffusionConditioning::new(vec![0.0; 5], 1, 1, 5);
        assert_eq!(pool.0.held_bytes() - before.0, 20);
        drop(held);

        // At a CFG of one the negative is not run, and is not counted when it is named.
        let both = r#""positive": {"storage_bytes": 24}, "negative": {"shape": [3, 7], "dtype": "BF16"}"#;
        assert_eq!(admitted_copies(&format!(r#""conditioning": {{"cfg": 1.0, {both}}}"#))?, 24);
        // At any other, each stream is counted once however many devices run the call,
        // beside the caller's other data.
        let guided = format!(r#""ranks": 2, "extra": 7, "conditioning": {{"cfg": 3.5, {both}}}"#);
        assert_eq!(admitted_copies(&guided)?, 7 + 24 + 3 * 7 * 4);
        assert_eq!(admitted_copies(r#""extra": 7"#)?, 7);

        for refused in [
            r#""cfg": 3.5, "positive": {"storage_bytes": 24}"#,
            r#""cfg": 1.0, "positive": {}"#,
            r#""cfg": 1.0, "positive": {"storage_bytes": 24, "shape": [6]}"#,
            r#""cfg": 1.0, "positive": {"storage_bytes": 24, "dtype": "I8"}"#,
            r#""cfg": 1.0, "positive": {"shape": [4294967296, 4294967296, 2]}"#,
        ] {
            assert!(admitted_copies(&format!(r#""conditioning": {{{refused}}}"#)).is_err(), "{refused}");
        }
        assert_eq!((pool.0.held_bytes(), pool.0.required_bytes()), before);
        Ok(())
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
            computed: Vec::new(),
            required: Arc::new(pool.admit_required(10 * MIB)),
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

    #[test]
    fn an_admission_reserves_the_rows_its_call_asks_for_and_stops_counting_each_once_allocated() {
        let pool = PlentifulPool::take();
        let before = pool.0.required_bytes();
        let (store, wanted) = rows("rows an admission reserves", &[10, 20, 30]);
        // Another call's run computed one of the rows already.
        drop(store.rows(&[20], fill).unwrap());
        let host = SharedHostWeights::new(&[4 * MIB]);
        load(&host, 0);
        let demand = HostDemand {
            total: 8 * MIB,
            streamed: 4 * MIB,
            largest: 4 * MIB,
            computed: vec![wanted],
            ..Default::default()
        };
        let owners: Owners = vec![host.clone(), store.clone()];
        let (admission, [required, persistent]) =
            admit_demand(&demand, 1, 0, owners.clone(), Vec::new()).unwrap();
        // The half of the weights that is missing, the two rows no one has, and the
        // largest read of what they are computed from. Rows are no part of the weights.
        assert_eq!((required, persistent), (4 * MIB + 2 * ROW + MIB, 8 * MIB));
        assert_eq!(pool.0.required_bytes(), before + required);
        // The row that was there is the call's to keep.
        assert_eq!(store.discard_cached_results(usize::MAX), 0);

        // A row stops counting when its store allocates it, without a word from the
        // caller, and a caller that then reports its model loaded takes it off once.
        store.rows(&[10], fill).unwrap();
        assert_eq!(admission.required.bytes(), required - ROW);
        assert_eq!(admission.loaded(&owners), required - ROW);
        store.rows(&[30, 10, 20], fill).unwrap();
        assert_eq!(admission.loaded(&owners), required - 2 * ROW);

        // A call admitted before its model was loaded counts every row. Told of the
        // model, it reserves them on the model's store and stops counting the ones there.
        let (early, [early_required, _]) = admit_demand(&demand, 1, 0, Vec::new(), Vec::new()).unwrap();
        assert_eq!(early_required, 8 * MIB + 3 * ROW + MIB);
        assert_eq!(early.loaded(&owners), 4 * MIB + MIB);
        drop(admission);
        assert_eq!(store.discard_cached_results(usize::MAX), 0, "a live call's rows were given up");
        drop(early);
        assert_eq!(pool.0.required_bytes(), before);
        assert_eq!(store.discard_cached_results(usize::MAX), 3 * ROW);
    }

    #[test]
    fn a_call_is_credited_no_computed_rows_as_copies_of_its_weights() {
        let _pool = PlentifulPool::take();
        // A loaded model's store holds rows of an earlier run. The call does not sample.
        let (store, unsampled) = rows("rows of a call that does not sample", &[]);
        let earlier = store.rows(&[10, 20], fill).unwrap();
        let demand = HostDemand { total: 8 * MIB, computed: vec![unsampled], ..Default::default() };
        let owners: Owners = vec![store.clone()];
        let (admission, [required, _]) = admit_demand(&demand, 1, 0, owners, Vec::new()).unwrap();
        // None of the weights is on the host, whatever the store holds.
        assert_eq!(required, 8 * MIB);
        assert_eq!(store.admission_holds().load(Ordering::Acquire), 0);
        drop((admission, earlier));
        assert_eq!(store.discard_cached_results(usize::MAX), 2 * ROW);
    }
}
