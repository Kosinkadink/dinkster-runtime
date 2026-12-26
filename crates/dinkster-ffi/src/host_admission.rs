//! Admission of the host memory a call requires. The caller names the weights it is about
//! to run; what they need is worked out here and counted in the process's `HostRamPool`.
use crate::{cstr_to_str, set_err, DkWeightOwners};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{HostRamPool, HostWeightHold, HostWeightOwner, RequiredHostBytes};
use dinkster_models::host_demand::{ComputedDemand, HostDemand, SampleSchedule, WeightSpec};
use dinkster_models::managed::{diffusion_family, DeclaredSchedule};
use dinkster_models::minimax_h3::refined_text_host_bytes;
use dinkster_models::unified::{DiffusionFamilyKind, HostCopy, HostCopyListener};
use dinkster_nn::computed_store::{ComputedReservation, ComputedStore};
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::c_char;
use std::sync::{Arc, Mutex, Weak};

fn one_rank() -> usize {
    1
}

fn stored_as_f32() -> String {
    "F32".to_string()
}

/// One conditioning input of a sampling call, as its caller holds it: the bytes its text
/// is stored in, or the shape of the text's tensor when it is one in memory, and the type
/// of its elements; and what the call passes with the text.
#[derive(Deserialize)]
struct StreamSpec {
    storage_bytes: Option<usize>,
    shape: Option<Vec<usize>>,
    /// `F64`, `F32`, `F16` or `BF16`.
    #[serde(default = "stored_as_f32")]
    dtype: String,
    /// Rows of the text the call passes a tag for.
    #[serde(default)]
    tags: usize,
    /// Values of each reference latent, and each frame guide, the call passes with the
    /// stream.
    #[serde(default)]
    latents: Vec<usize>,
}

impl StreamSpec {
    /// Values of the stream's text.
    fn elements(&self) -> Result<usize> {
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
        Ok(elements)
    }

    /// What a sampler copies of the stream.
    fn copies(&self) -> Result<ConditioningStream> {
        Ok(ConditioningStream::new(self.elements()?, self.tags, self.latents.clone()))
    }
}

/// What a sampler copies of one conditioning stream: the values of its text, the rows it
/// is passed a tag for, and the values of each reference latent and frame guide passed
/// with it. An admission counts a declared stream by these, and they are what a prompt a
/// call hands over is compared with. Two are equal when the same is copied for both, in
/// whatever order the latents were named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConditioningStream {
    text: usize,
    tags: usize,
    latents: Vec<usize>,
}

impl ConditioningStream {
    pub(crate) fn new(text: usize, tags: usize, mut latents: Vec<usize>) -> Self {
        latents.sort_unstable();
        Self { text, tags, latents }
    }
}

/// Host bytes a sampling call of `family` on `ranks` devices holds for `stream`: what
/// the function that imports the stream copies, once for all devices, and what the
/// family's model then makes of the text on each device. A call that declares no sampler
/// is counted as the MiniMax H3 import copies: the text, and the tags and latents passed
/// with it.
fn copied_bytes(
    family: Option<DiffusionFamilyKind>,
    ranks: usize,
    stream: &ConditioningStream,
) -> Result<usize> {
    let text = stream.text;
    let imported = match family {
        Some(DiffusionFamilyKind::Flux1) => {
            ensure!(
                stream.tags == 0 && stream.latents.is_empty(),
                "Flux.1 takes no tags or latents with its text"
            );
            Some(crate::flux::prompt_host_bytes(text))
        }
        Some(DiffusionFamilyKind::QwenImage) => {
            ensure!(
                stream.tags == 0 && stream.latents.is_empty(),
                "Qwen-Image takes no tags or latents with its text"
            );
            Some(crate::qwen_image::prompt_host_bytes(text))
        }
        Some(DiffusionFamilyKind::Wan) => {
            ensure!(
                stream.tags == 0 && stream.latents.is_empty(),
                "Wan takes no tags or latents with its text"
            );
            Some(crate::wan::prompt_host_bytes(text))
        }
        _ => crate::sampling::prompt_host_bytes(text, stream.tags, &stream.latents),
    };
    // A MiniMax H3 model refines the text it is given and keeps the refined text with
    // the prompt for the call. Each device's model refines for itself.
    let refined = match family {
        Some(DiffusionFamilyKind::MiniMaxH3) => {
            refined_text_host_bytes(text).and_then(|bytes| bytes.checked_mul(ranks))
        }
        _ => Some(0),
    };
    imported
        .zip(refined)
        .and_then(|(imported, refined)| imported.checked_add(refined))
        .context("Invalid conditioning size")
}

/// The conditioning a sampling call is given.
#[derive(Deserialize)]
struct ConditioningSpec {
    cfg: f32,
    positive: StreamSpec,
    negative: Option<StreamSpec>,
}

impl ConditioningSpec {
    /// The streams a sampler runs at this CFG, in the order it copies them: the positive,
    /// then the negative when the CFG is not one.
    fn streams(&self) -> Result<Vec<ConditioningStream>> {
        let mut streams = vec![self.positive.copies()?];
        if crate::sampling::runs_negative(self.cfg) {
            let negative = self.negative.as_ref().context("CFG requires negative conditioning")?;
            streams.push(negative.copies()?);
        }
        Ok(streams)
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
    pub(crate) schedule: Option<DeclaredSchedule>,
}

impl AdmissionSpec {
    /// The conditioning streams the call's sampler runs, in the order it copies them, as
    /// the admission counts them. None for a call that declared no conditioning.
    pub(crate) fn declared_streams(&self) -> Result<Vec<ConditioningStream>> {
        self.conditioning.as_ref().map_or_else(|| Ok(Vec::new()), ConditioningSpec::streams)
    }

    /// Host bytes of the copies the call's sampler makes of its conditioning. The sampler
    /// is the diffusion family among the call's weights; a call that declares several is
    /// counted at the most any of them copies.
    fn conditioning_bytes(&self) -> Result<usize> {
        let streams = self.declared_streams()?;
        if streams.is_empty() {
            return Ok(0);
        }
        let mut families: Vec<_> = self.weights.iter().filter_map(diffusion_family).map(Some).collect();
        if families.is_empty() {
            families.push(None);
        }
        let mut most = 0;
        for family in families {
            let mut bytes = 0usize;
            for stream in &streams {
                bytes = bytes.checked_add(copied_bytes(family, self.ranks, stream)?)
                    .context("Invalid conditioning size")?;
            }
            most = most.max(bytes);
        }
        Ok(most)
    }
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
    /// The sampler's copies of the call's conditioning.
    conditioning: Arc<CopyCount>,
    /// Its copies of the control hints the call hands its weights.
    hints: Arc<CopyCount>,
}

/// What an admission counted for one kind of copy the call's sampler makes of what the
/// call hands it, and what the copies that are held now have taken off that count.
#[derive(Default)]
struct CopyCount {
    /// Bytes the admission counted for the copies.
    reserved: usize,
    held: Mutex<HeldCopies>,
}

#[derive(Default)]
struct HeldCopies {
    /// Bytes taken off the admission's count, never more than `reserved`.
    credited: usize,
    /// By the address of each copy: the bytes it took off, and the holders that named it.
    copies: HashMap<usize, (usize, usize)>,
}

/// A sampler's copies of a call's conditioning, or of its control hints, held. The pool
/// counts a copy as held from the moment it is made, so for as long as this lives the
/// admission does not count its bytes as ones the call has yet to allocate. When it is
/// dropped the copies are let go and the admission counts their bytes again: the next
/// sample under the same admission makes its copies anew and finds its room kept.
pub(crate) struct CopiedInputs(Arc<HeldInputs>);

impl CopiedInputs {
    /// What to tell of a copy a model makes of the conditioning after this was made, such
    /// as text it refines on its first pass: the copy is held with the others from then on.
    pub(crate) fn listener(&self) -> Weak<dyn HostCopyListener> {
        let held: Arc<dyn HostCopyListener> = self.0.clone();
        Arc::downgrade(&held)
    }
}

struct HeldInputs {
    count: Arc<CopyCount>,
    required: Weak<RequiredHostBytes>,
    copies: Mutex<Vec<Arc<dyn HostCopy>>>,
}

impl HostCopyListener for HeldInputs {
    /// Holds `copy`. Its bytes stop counting as ones the call has yet to allocate, as far
    /// as the admission counted bytes for copies of its kind that no held copy has taken
    /// off. A copy that is held already, by another rank or a call made again, takes
    /// nothing off a second time.
    fn copied(&self, copy: &Arc<dyn HostCopy>) {
        let count = &self.count;
        let mut held = count.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let address = Arc::as_ptr(copy) as *const () as usize;
        match held.copies.get_mut(&address) {
            Some((_, holders)) => *holders += 1,
            None => {
                let bytes = copy.counted_bytes().min(count.reserved - held.credited);
                // An admission that was released counts nothing any more.
                let credit = self.required.upgrade().map_or(0, |required| required.note_allocated(bytes));
                held.credited += credit;
                held.copies.insert(address, (credit, 1));
            }
        }
        drop(held);
        self.copies.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(copy.clone());
    }
}

impl Drop for HeldInputs {
    fn drop(&mut self) {
        let mut held = self.count.held.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut returned = 0;
        let copies = self.copies.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner());
        for copy in copies.iter() {
            let address = Arc::as_ptr(copy) as *const () as usize;
            let Some((bytes, holders)) = held.copies.get_mut(&address) else { continue };
            *holders -= 1;
            if *holders == 0 {
                returned += *bytes;
                held.copies.remove(&address);
            }
        }
        held.credited -= returned;
        // An admission that was released counts nothing any more.
        if let Some(required) = self.required.upgrade() {
            required.note_returned(returned);
        }
    }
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

    /// Says that the sampler holds `copies` of the call's conditioning: the buffers it
    /// made of the streams the admission was told of, and only those it did make. Their
    /// bytes stop counting as ones the call has yet to allocate until the result is
    /// dropped, which lets the copies go.
    ///
    /// No more is taken off than the admission counted for conditioning, so what it
    /// counts for the caller's other data, for weights and for rows is never touched: a
    /// copy larger than was declared, or one of a stream the admission did not count,
    /// stays counted by the pool alone. A copy that is named again while it is held, by
    /// another rank or a call made again, takes nothing off a second time.
    pub(crate) fn conditioning_copied(&self, copies: &[Arc<dyn HostCopy>]) -> CopiedInputs {
        self.copied(&self.conditioning, copies)
    }

    /// Says that the sampler holds `copies` of the control hints the call handed its
    /// weights: one buffer for each hint it applies, shared by every rank. Their bytes
    /// stop counting as ones the call has yet to allocate until the result is dropped.
    ///
    /// No more is taken off than the admission counted for hints, each copy once however
    /// often it is named. What the admission counts for the weights of a control, for the
    /// patch rows, hint crops and modulation of each rank and for conditioning is never
    /// touched, so nothing a rank makes of a hint is named here, and a control the
    /// sampler skips has no copy to name.
    pub(crate) fn hints_copied(&self, copies: &[Arc<dyn HostCopy>]) -> CopiedInputs {
        self.copied(&self.hints, copies)
    }

    fn copied(&self, count: &Arc<CopyCount>, copies: &[Arc<dyn HostCopy>]) -> CopiedInputs {
        let held = HeldInputs {
            count: Arc::clone(count),
            required: Arc::downgrade(&self.required),
            copies: Mutex::default(),
        };
        for copy in copies {
            held.copied(copy);
        }
        CopiedInputs(Arc::new(held))
    }
}

pub(crate) type Owners = Vec<Arc<dyn HostWeightOwner>>;

pub(crate) fn admit(spec: &AdmissionSpec, owners: Owners, factors: Owners) -> Result<(DkHostAdmission, [usize; 2])> {
    ensure!(
        (1..=dinkster_hal::multigpu::MAX_WORKGROUP_RANKS).contains(&spec.ranks),
        "invalid rank count for host admission"
    );
    let conditioning = spec.conditioning_bytes()?;
    let copied = spec.extra.checked_add(conditioning).context("Invalid size of the caller's data")?;
    let (mut admission, sizes) = admit_demand(&demand_of(spec)?, spec.ranks, copied, owners, factors)?;
    admission.conditioning = Arc::new(CopyCount { reserved: conditioning, ..Default::default() });
    Ok((admission, sizes))
}

/// Admits `ranks` running weights of `demand` beside `extra` bytes of the caller's data.
/// The control hints of `demand` are counted beside both: they are copies the call makes
/// when it samples, not weights, so no weight copy the host has stands in for them and
/// no weight that is loaded later takes them off.
pub(crate) fn admit_demand(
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

    // Each rank's share is a size the caller's hints are part of.
    demand
        .per_rank
        .checked_add(demand.factors)
        .and_then(|each| each.checked_mul(ranks))
        .and_then(|all| all.checked_add(demand.total))
        .context("The weights of a call add up to no size")?;
    let (needed, counts_on_copies) = demand.required(ranks, held, held_factors, rows);
    // Copies the figure does not count on may give way to it. The rows stay reserved.
    let weight_hold = counts_on_copies.then_some(weight_hold);
    let required = [staged, extra, demand.hints]
        .into_iter()
        .try_fold(needed, usize::checked_add)
        .context("Invalid size of the caller's data")?;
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
        conditioning: Arc::default(),
        hints: Arc::new(CopyCount { reserved: demand.hints, ..Default::default() }),
    };
    Ok((admission, [required, demand.persistent(ranks)]))
}

fn demand_of(spec: &AdmissionSpec) -> Result<HostDemand> {
    let schedule = spec.schedule.as_ref();
    let schedule = schedule.map(|named| SampleSchedule { steps: named.steps, sampler: &named.sampler });
    let mut demand = HostDemand::default();
    for weights in &spec.weights {
        demand = demand.beside(weights.demand(schedule)?)?;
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
/// `shape` of its tensor, and the `dtype` of its elements (`F32` unless given), which
/// describe the stream's text; and, when the call passes them with the text, `tags`, the
/// rows it passes a tag for, and `latents`, the values of each reference latent and
/// frame guide. The bytes of the copies the sampler among `weights` makes of the streams
/// it runs are counted here and are no part of `extra`: for Flux.1 a stream's copy of its
/// pooled vector is counted with its text, and for MiniMax H3 the text each device's
/// model refines from the stream, 10,752 bytes for each 5,120 values of text. The copy
/// the sampler makes of the hint of each control among `weights` is counted here too, at
/// the control's `latent` and its `channels`, 24 unless it names 49, and is no part of
/// `extra` either.
/// `owners` are the weights of the models that are already loaded and `factors` their
/// ranks' adapter factors.
///
/// Writes `[required, persistent]` to `out`: the host bytes the call must be able to
/// allocate, and the bytes its weights occupy with nothing on a device, which no copy
/// of conditioning or of a hint is part of. Copies the first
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
    let _span = dinkster_hal::span_trace::call("dk_host_admit");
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
    let _span = dinkster_hal::span_trace::call("dk_host_admission_release");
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
    let _span = dinkster_hal::span_trace::call("dk_host_demand");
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

        // The sampler is the diffusion family among the call's weights. A Flux.1 sampler
        // also copies the pooled vector of each stream it runs; one that is given the
        // text alone, or a call that samples nothing, copies the text.
        let streams = r#""positive": {"storage_bytes": 24}, "negative": {"shape": [3, 7], "dtype": "BF16"}"#;
        let counted = |weights: &str, cfg: f32| -> Result<usize> {
            let spec: AdmissionSpec = serde_json::from_str(&format!(
                r#"{{"weights": [{weights}], "conditioning": {{"cfg": {cfg:?}, {streams}}}}}"#
            ))?;
            spec.conditioning_bytes()
        };
        let pooled = 4 * dinkster_models::flux::FLUX1_POOLED_DIM;
        let flux = r#"{"kind": "flux1.diffusion", "path": "flux.safetensors"}"#;
        let h3 = r#"{"kind": "minimax_h3.diffusion", "path": "h3.safetensors"}"#;
        let encoder = r#"{"kind": "t5.text", "path": "t5.safetensors"}"#;
        assert_eq!(counted(flux, 1.0)?, 24 + pooled);
        assert_eq!(counted(flux, 3.5)?, 24 + 84 + 2 * pooled);
        assert_eq!(counted(encoder, 3.5)?, 24 + 84);
        // A MiniMax H3 model also refines the text of each stream it runs, to a row of
        // 5376 BF16 values for each 5120 values of text or part of them.
        let row = 2 * 5376;
        assert_eq!(counted(h3, 1.0)?, 24 + row);
        assert_eq!(counted(h3, 3.5)?, 24 + 84 + 2 * row);
        // The text is copied once for every device, and refined by each device's model.
        let prompt = |ranks: usize, shape: &str| -> Result<usize> {
            let spec: AdmissionSpec = serde_json::from_str(&format!(
                r#"{{"weights": [{h3}], "ranks": {ranks}, "conditioning": {{"cfg": 1.0,
                    "positive": {{"shape": {shape}}}}}}}"#
            ))?;
            spec.conditioning_bytes()
        };
        assert_eq!(prompt(1, "[1, 300, 5120]")?, 4 * 300 * 5120 + 300 * row);
        assert_eq!(prompt(2, "[1, 300, 5120]")?, 4 * 300 * 5120 + 2 * 300 * row);
        assert_eq!(prompt(1, "[300, 5120]")?, prompt(1, "[1, 300, 5120]")?);
        assert_eq!(prompt(1, "[5121]")?, 4 * 5121 + 2 * row);
        // Tags and latents the call passes with a stream are copied with its text: a
        // 64-bit tag for each tagged row, and each latent as it is.
        let with_attached = |weights: &str, cfg: f32| -> Result<AdmissionSpec> {
            Ok(serde_json::from_str(&format!(
                r#"{{"weights": [{weights}], "conditioning": {{"cfg": {cfg:?},
                    "positive": {{"shape": [3, 2], "tags": 3, "latents": [48, 5]}},
                    "negative": {{"storage_bytes": 16, "latents": [7]}}}}}}"#
            ))?)
        };
        let attached = |weights: &str, cfg: f32| with_attached(weights, cfg)?.conditioning_bytes();
        assert_eq!(attached(h3, 1.0)?, 4 * (6 + 48 + 5) + 8 * 3 + row);
        assert_eq!(attached(h3, 3.5)?, 4 * (6 + 48 + 5) + 8 * 3 + 4 * (4 + 7) + 2 * row);
        assert_eq!(attached(encoder, 1.0)?, 4 * (6 + 48 + 5) + 8 * 3);
        assert!(attached(flux, 1.0).is_err(), "Flux.1 copies no tags or latents");
        // The streams an admission says the sampler runs are the ones it counted, in the
        // order they are copied: the positive, then the negative when the CFG is not
        // one. The latents of a stream are in no order, and their sizes are not summed.
        let stream = ConditioningStream::new;
        let positive = stream(6, 3, vec![5, 48]);
        assert_eq!(with_attached(h3, 1.0)?.declared_streams()?, [positive.clone()]);
        assert_eq!(with_attached(h3, 3.5)?.declared_streams()?, [positive.clone(), stream(4, 0, vec![7])]);
        for other in [stream(7, 3, vec![5, 48]), stream(6, 2, vec![5, 48]), stream(6, 3, vec![53]), stream(6, 3, vec![5, 47])] {
            assert_ne!(other, positive);
        }
        let none: AdmissionSpec = serde_json::from_str(r#"{"weights": []}"#)?;
        assert_eq!(none.declared_streams()?, []);
        let unguided: AdmissionSpec =
            serde_json::from_str(r#"{"weights": [], "conditioning": {"cfg": 3.5, "positive": {"shape": [6]}}}"#)?;
        assert!(unguided.declared_streams().is_err(), "the CFG runs a negative the call did not declare");
        let huge = format!(r#"{{"weights": [{h3}], "conditioning": {{"cfg": 1.0,
            "positive": {{"shape": [3, 2], "latents": [{}, {}]}}}}}}"#, usize::MAX / 4, usize::MAX / 4);
        assert!(serde_json::from_str::<AdmissionSpec>(&huge)?.conditioning_bytes().is_err());

        // A call that declares more than one sampler is counted for the one that copies most.
        assert!(pooled < row);
        assert_eq!(counted(&format!("{encoder}, {h3}, {flux}"), 3.5)?, 24 + 84 + 2 * row);
        assert_eq!(counted(&format!("{flux}, {h3}"), 1.0)?, 24 + row);
        assert_eq!(counted(&format!("{encoder}, {flux}"), 3.5)?, 24 + 84 + 2 * pooled);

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

    /// While a sampler holds its copies of the conditioning, the admission counts only
    /// what the call has yet to allocate: the pool counts each copy from the moment it is
    /// made. Only copies that were made are taken off, never more than the admission
    /// counted for conditioning and never the same copy twice, and they count again once
    /// the copies are let go, so a second sample under the admission has its room.
    #[test]
    fn an_admission_stops_counting_conditioning_while_the_sampler_holds_its_copies() -> Result<()> {
        let pool = PlentifulPool::take();
        let before = (pool.0.held_bytes(), pool.0.required_bytes());
        let required = || pool.0.required_bytes() - before.1;
        let admitted = |cfg: f32| -> Result<DkHostAdmission> {
            let call = format!(
                r#"{{"weights": [], "extra": 7, "conditioning": {{"cfg": {cfg:?},
                    "positive": {{"storage_bytes": 24}}, "negative": {{"shape": [3, 7], "dtype": "BF16"}}}}}}"#
            );
            Ok(admit(&serde_json::from_str(&call)?, Vec::new(), Vec::new())?.0)
        };
        let copy = |values: usize| -> Arc<dyn HostCopy> {
            dinkster_models::unified::ConditioningBuffer::shared(vec![0.0; values])
        };

        // Guidance runs both streams: 24 and 84 bytes beside 7 of the caller's own.
        let admission = admitted(3.5)?;
        assert_eq!(required(), 7 + 24 + 84);
        // The positive is copied and the negative fails: only the copy made is taken off,
        // and the call that failed leaves the admission as it was.
        let positive = copy(6);
        assert_eq!((pool.0.held_bytes() - before.0, required()), (24, 115), "a copy is counted twice");
        let partial = admission.conditioning_copied(&[positive.clone()]);
        assert_eq!(required(), 115 - 24);
        // A second rank naming the one copy takes off none of what the negative is
        // counted at.
        let second_rank = admission.conditioning_copied(&[positive.clone()]);
        assert_eq!(required(), 115 - 24);
        drop((partial, second_rank, positive));
        assert_eq!((pool.0.held_bytes() - before.0, required()), (0, 115));

        // Both are copied: what stays counted is the caller's other data.
        let (positive, negative) = (copy(6), copy(21));
        let held = admission.conditioning_copied(&[positive.clone(), negative.clone()]);
        assert_eq!(required(), 7);
        // The same copies named again, as by a second rank, take nothing off twice, and
        // letting one naming go leaves the other's standing.
        let again = admission.conditioning_copied(&[negative.clone(), positive.clone()]);
        assert_eq!(required(), 7);
        drop(again);
        assert_eq!(required(), 7);
        drop((held, positive, negative));
        assert_eq!((pool.0.held_bytes() - before.0, required()), (0, 115));

        // A copy a model makes of a stream after the sampler took its own, as refined
        // text is, comes off when the holder of the sampler's copies is told of it:
        // once, however often it is named, and no further than conditioning was counted.
        let positive = copy(6);
        let held = admission.conditioning_copied(&[positive.clone()]);
        let told = held.listener().upgrade().expect("the copies are held");
        let (refined, large) = (copy(10), copy(40));
        told.copied(&refined);
        assert_eq!(required(), 115 - 24 - 40);
        let second_rank = admission.conditioning_copied(&[positive.clone(), refined.clone()]);
        assert_eq!(required(), 115 - 24 - 40);
        told.copied(&large);
        assert_eq!(required(), 7);
        drop((told, second_rank));
        assert_eq!(required(), 7);
        let listener = held.listener();
        drop(held);
        assert!(listener.upgrade().is_none());
        drop((positive, refined, large));
        assert_eq!((pool.0.held_bytes() - before.0, required()), (0, 115));

        // The admission samples again. A copy larger than was declared takes off no more
        // than conditioning was counted at.
        let (positive, negative) = (copy(100), copy(21));
        let held = admission.conditioning_copied(&[positive.clone(), negative.clone()]);
        assert_eq!(required(), 7);
        // The admission is released while the copies are held: nothing of it is counted
        // from then on, and letting the copies go counts nothing again.
        drop(admission);
        assert_eq!(required(), 0);
        drop((held, positive, negative));
        assert_eq!((pool.0.held_bytes(), pool.0.required_bytes()), before);

        // At a CFG of one only the positive was counted. A sampler that copies a negative
        // it was handed all the same takes off the positive's bytes and no others.
        let admission = admitted(1.0)?;
        assert_eq!(required(), 7 + 24);
        let (positive, negative) = (copy(6), copy(21));
        let held = admission.conditioning_copied(&[negative.clone(), positive.clone()]);
        assert_eq!(required(), 7);
        drop(held);
        assert_eq!(required(), 7 + 24);

        // An admission that counted no conditioning has nothing to take off.
        let plain = admit(&serde_json::from_str(r#"{"weights": [], "extra": 7}"#)?, Vec::new(), Vec::new())?.0;
        let held = plain.conditioning_copied(&[positive.clone()]);
        assert_eq!(required(), 7 + 24 + 7);
        drop((held, plain, admission, positive, negative));
        assert_eq!((pool.0.held_bytes(), pool.0.required_bytes()), before);
        Ok(())
    }

    /// The hints of a call's controls are counted beside its weights and are no part of
    /// what the weights keep. They stop counting while the sampler holds its copy of
    /// each, once however many ranks read it, and count again when the sample returns,
    /// also one that failed with a hint copied. Nothing else takes them off: not weights
    /// that load, and not a copy of conditioning.
    #[test]
    fn an_admission_counts_control_hints_apart_from_weights_until_the_sampler_holds_them() -> Result<()> {
        let pool = PlentifulPool::take();
        let before = (pool.0.held_bytes(), pool.0.required_bytes());
        let required = || pool.0.required_bytes() - before.1;
        let copy = |values: usize| -> Arc<dyn HostCopy> {
            dinkster_models::unified::ConditioningBuffer::shared(vec![0.0; values])
        };
        // Two controls of a [2, 3, 4] video on two ranks: a hint of 24 channels and one of
        // 49, patches of 4 MiB in all, and 1000 bytes of rows and scratch for each rank.
        let (narrow, wide) = (4 * 24 * 24, 4 * 49 * 24);
        let patches = SharedHostWeights::new(&[4 * MIB]);
        let demand =
            HostDemand { total: 4 * MIB, per_rank: 1000, hints: narrow + wide, ..Default::default() };
        // 7 bytes of the caller's own and a text of 24 are counted beside them.
        let (mut admission, sizes) = admit_demand(&demand, 2, 7 + 24, vec![patches.clone()], Vec::new())?;
        admission.conditioning = Arc::new(CopyCount { reserved: 24, ..Default::default() });
        let idle = 4 * MIB + 2 * 1000 + 7 + 24 + narrow + wide;
        assert_eq!(sizes, [idle, 4 * MIB + 2 * 1000], "a hint is not kept with the weights");
        assert_eq!(required(), idle);

        // The first hint is copied and the call fails before the second is: only the
        // copy made is taken off, and the failed call leaves the admission as it was.
        let first = copy(24 * 24);
        let partial = admission.hints_copied(&[first.clone()]);
        assert_eq!(required(), idle - narrow);
        drop((partial, first));
        assert_eq!((pool.0.held_bytes() - before.0, required()), (0, idle));

        // Both are copied. A second rank that names them takes nothing more off, and
        // neither does anything a rank makes of a hint, were it named.
        let (first, second) = (copy(24 * 24), copy(49 * 24));
        let held = admission.hints_copied(&[first.clone(), second.clone()]);
        assert_eq!(required(), idle - narrow - wide);
        let second_rank = admission.hints_copied(&[first.clone(), second.clone()]);
        let rows = copy(196 * 12);
        let made_of_a_hint = admission.hints_copied(&[rows.clone()]);
        assert_eq!(required(), idle - narrow - wide);
        // The text comes off its own count, and no further than that.
        let text = copy(100);
        let prompt = admission.conditioning_copied(&[text.clone()]);
        assert_eq!(required(), idle - narrow - wide - 24);
        drop((held, made_of_a_hint, rows, prompt, text));
        assert_eq!(required(), idle - narrow - wide, "the second rank still holds both hints");
        drop((second_rank, first, second));
        assert_eq!((pool.0.held_bytes() - before.0, required()), (0, idle));

        // A hint larger than its control declared comes off no further than hints were
        // counted, so the text and the weights keep their room.
        let oversized = copy(2 * 49 * 24 + 24 * 24);
        let held = admission.hints_copied(&[oversized.clone()]);
        assert_eq!(required(), idle - narrow - wide);
        drop((held, oversized));

        // The patches load, and another model loads more than was left for weights: the
        // hints stay counted until they are copied.
        load(&patches, 0);
        let late = SharedHostWeights::new(&[4 * MIB]);
        load(&late, 0);
        let owners: Owners = vec![patches.clone(), late.clone()];
        assert_eq!(admission.loaded(&owners), 7 + 24 + narrow + wide);
        let first = copy(24 * 24);
        let held = admission.hints_copied(&[first.clone()]);
        assert_eq!(required(), 7 + 24 + wide);
        drop((held, first, admission, owners, patches, late));
        assert_eq!((pool.0.held_bytes(), pool.0.required_bytes()), before);

        // Hints no size holds are refused, as is a rank count that makes the rows none.
        let huge = HostDemand { hints: usize::MAX, ..Default::default() };
        assert!(admit_demand(&huge, 1, 1, Vec::new(), Vec::new()).is_err());
        let rows = HostDemand { per_rank: usize::MAX / 2 + 1, ..Default::default() };
        assert!(admit_demand(&rows, 2, 0, Vec::new(), Vec::new()).is_err());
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
            conditioning: Arc::default(),
            hints: Arc::default(),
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
