//! Rows a model computes from its checkpoint and can compute again, kept on the host by
//! the rules of the process's `HostRamPool`.
//!
//! Some models turn a position in the sampling schedule into a row of values that every
//! block reads, by a pass over checkpoint weights that costs far more than keeping the
//! row. The model knows which rows a run asks for, how long a row is and how to fill
//! rows. What happens to their memory is decided here, the same way for every model:
//!
//! - One store serves every model of a checkpoint (`ComputedStore::shared`), and a row is
//!   computed once for all of them. A caller that asks for a row another caller is
//!   computing waits for that row instead of computing it again.
//! - The store allocates each row at the length the model declared and counts exactly
//!   those bytes in the pool. A row that cannot be made is an error for a step that needs
//!   it and is passed over when it was only being computed ahead of its step.
//! - A call that was admitted reserves its rows (`ComputedReservation`). Its admission
//!   counted the missing ones among the bytes the call must allocate, so they are computed
//!   without asking the pool again, they stop counting as bytes yet to allocate the moment
//!   they are allocated, and they stay until the admission ends.
//! - Every other row is an optional copy. It is computed ahead of its step only when the
//!   pool has room for it, kept while a run that named it goes on (`ComputedPlan`), and
//!   given up when the pool asks for memory. A row in use is never dropped.
use crate::shared_host::{DiskSourceStamp, NEXT_SHARED_HOST_ID};
use anyhow::{ensure, Context, Result};
use dinkster_hal::{HostRamPool, HostRamReclaimer, HostWeightOwner, RequiredHostBytes};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError, Weak};

/// A fill that fails or panics leaves the rows it was given out of the store, so what a
/// lock guards is whole whether or not a holder unwound.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Whether sorted `keys` hold one within `slack` of `key`.
fn names(keys: &[u64], key: u64, slack: u64) -> bool {
    let from = keys.partition_point(|&k| k < key.saturating_sub(slack));
    keys.get(from).is_some_and(|&k| k <= key.saturating_add(slack))
}

fn sorted(keys: &[u64]) -> Vec<u64> {
    keys.iter().copied().collect::<BTreeSet<_>>().into_iter().collect()
}

/// One computed row. Its bytes are counted in the pool from the moment they are allocated
/// until the row is dropped, wherever it is by then.
pub struct ComputedRow(Box<[f32]>);

impl ComputedRow {
    fn alloc(len: usize) -> Result<Self> {
        let layout = std::alloc::Layout::array::<f32>(len).ok().filter(|layout| layout.size() > 0);
        let layout = layout.context("Invalid computed row length")?;
        // Zeroed memory is not touched before the model fills it.
        let values = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<f32>();
        ensure!(!values.is_null(), "Could not allocate a computed row of {} bytes", layout.size());
        HostRamPool::global().note_alloc(layout.size());
        // SAFETY: `values` is a live allocation of `len` zeroed `f32` made with the layout a
        // boxed slice of that length is freed with.
        Ok(Self(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(values, len)) }))
    }
}

impl Drop for ComputedRow {
    fn drop(&mut self) {
        HostRamPool::global().note_free(std::mem::size_of_val(&*self.0));
    }
}

impl std::ops::Deref for ComputedRow {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl std::ops::DerefMut for ComputedRow {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

/// The keys a run will ask for. While it is alive their rows are kept as long as the pool
/// has room for them.
pub struct ComputedPlan(Arc<[u64]>);

/// What an admitted call counts on of a store's rows.
struct Reserved {
    /// Every row the call will ask for, sorted. None of them is dropped while this lives.
    keys: Vec<u64>,
    row_bytes: usize,
    /// The rows among them that the admission counts among the bytes it has yet to allocate.
    pending: Mutex<Vec<u64>>,
    /// Where the admission counts those bytes.
    funding: OnceLock<Weak<RequiredHostBytes>>,
}

impl Reserved {
    /// Takes the pending rows that `present` says a store has off what the admission
    /// counts.
    fn credit(&self, present: impl Fn(u64) -> bool) {
        let mut pending = lock(&self.pending);
        let before = pending.len();
        pending.retain(|&key| !present(key));
        if let Some(funding) = self.funding.get().and_then(Weak::upgrade) {
            funding.note_allocated((before - pending.len()) * self.row_bytes);
        }
    }

    /// `credit`, once the admission has said where it counts the pending rows. Until then
    /// the admission is still reading how many there are, and they stay as it read them.
    fn settle(&self, present: impl Fn(u64) -> bool) {
        if self.funding.get().is_some() {
            self.credit(present);
        }
    }
}

/// The rows of one store that an admitted call will ask for. The store keeps them until
/// this is dropped. The ones it lacked when the call was admitted (`missing_bytes`) are
/// bytes the call must allocate: the store computes them without asking the pool, and the
/// admission stops counting each one as it is allocated (`fund`).
pub struct ComputedReservation {
    reserved: Arc<Reserved>,
    store: OnceLock<Arc<dyn HostWeightOwner>>,
}

impl ComputedReservation {
    /// A reservation of the rows `keys` of `row_bytes` each, on no store yet: all of them
    /// count as missing until `attach` finds the ones a store has.
    pub fn new(keys: &[u64], row_bytes: usize) -> Self {
        let keys = sorted(keys);
        Self {
            reserved: Arc::new(Reserved {
                pending: Mutex::new(keys.clone()),
                keys,
                row_bytes,
                funding: OnceLock::new(),
            }),
            store: OnceLock::new(),
        }
    }

    /// Reserves the rows on `owner`, which must be a store of rows of the reserved size.
    /// The rows it has no longer count as missing. A reservation attaches once: a second
    /// call, with the same store or another, changes nothing.
    pub fn attach(&self, owner: &Arc<dyn HostWeightOwner>) -> Result<()> {
        let store = ComputedStore::of(&**owner)
            .context("Computed rows were reserved on an owner that is not a store of them")?;
        ensure!(
            store.row_bytes() == self.reserved.row_bytes,
            "A call counted {} bytes for each computed row of {}, which allocates {}",
            self.reserved.row_bytes,
            store.kind,
            store.row_bytes()
        );
        if self.store.set(owner.clone()).is_err() {
            return Ok(());
        }
        lock(&store.claims).reserved.push(Arc::downgrade(&self.reserved));
        // A store in the middle of computing rows settles this reservation when it is done.
        if let Some(rows) = try_lock(&store.rows) {
            self.reserved.credit(|key| store.near(&rows, key).is_some());
        }
        Ok(())
    }

    /// Bytes of the reserved rows that no store is known to have.
    pub fn missing_bytes(&self) -> usize {
        lock(&self.reserved.pending).len() * self.reserved.row_bytes
    }

    /// Says where the admission counts `missing_bytes`. From now on each missing row stops
    /// counting there when its store has it.
    pub fn fund(&self, required: &Arc<RequiredHostBytes>) {
        if self.reserved.funding.set(Arc::downgrade(required)).is_err() {
            return;
        }
        if let Some(store) = self.store.get().and_then(|owner| ComputedStore::of(&**owner)) {
            if let Some(rows) = try_lock(&store.rows) {
                self.reserved.settle(|key| store.near(&rows, key).is_some());
            }
        }
    }
}

#[derive(Default)]
struct Claims {
    reserved: Vec<Weak<Reserved>>,
    planned: Vec<Weak<[u64]>>,
}

/// The claims that are live at one moment.
struct LiveClaims {
    reserved: Vec<Arc<Reserved>>,
    planned: Vec<Arc<[u64]>>,
    slack: u64,
}

impl LiveClaims {
    fn reserves(&self, key: u64) -> bool {
        self.reserved.iter().any(|reserved| names(&reserved.keys, key, self.slack))
    }

    fn plans(&self, key: u64) -> bool {
        self.planned.iter().any(|keys| names(keys, key, self.slack))
    }
}

type Rows = BTreeMap<u64, Arc<ComputedRow>>;

/// The computed rows of one kind for one checkpoint.
pub struct ComputedStore {
    kind: &'static str,
    source: DiskSourceStamp,
    row_len: usize,
    /// Keys this close name the same row: one position reaches the store through
    /// different arithmetic at different moments of a run.
    slack: u64,
    id: usize,
    /// Held while rows are computed, so a row is computed once and none is dropped under
    /// a caller that is assembling from it.
    rows: Mutex<Rows>,
    /// Bytes of the rows in `rows`, readable while they are being computed.
    held_bytes: AtomicUsize,
    /// What live admissions reserved and live runs named. Locked after `rows`, never before.
    claims: Mutex<Claims>,
    last_use: AtomicU64,
    admission_holds: AtomicUsize,
}

type Registry = Mutex<HashMap<(&'static str, DiskSourceStamp), Weak<ComputedStore>>>;

impl ComputedStore {
    /// The store of `kind` rows for the checkpoint at `path`, each row `row_len` values
    /// long: the one every model of that checkpoint shares, made on first use.
    pub fn shared(kind: &'static str, path: &Path, row_len: usize, slack: u64) -> Result<Arc<Self>> {
        static STORES: OnceLock<Registry> = OnceLock::new();
        let source = DiskSourceStamp::capture(path)?;
        let mut stores = lock(STORES.get_or_init(Default::default));
        stores.retain(|_, store| store.strong_count() > 0);
        if let Some(store) = stores.get(&(kind, source.clone())).and_then(Weak::upgrade) {
            ensure!(
                (store.row_len, store.slack) == (row_len, slack),
                "Two layouts were declared for the {kind} rows of one checkpoint"
            );
            return Ok(store);
        }
        let store = Arc::new(Self {
            kind,
            source: source.clone(),
            row_len,
            slack,
            id: NEXT_SHARED_HOST_ID.fetch_add(1, Ordering::Relaxed),
            rows: Mutex::default(),
            held_bytes: AtomicUsize::new(0),
            claims: Mutex::default(),
            last_use: AtomicU64::new(HostRamPool::global().next_tick()),
            admission_holds: AtomicUsize::new(0),
        });
        let holder: Arc<dyn HostRamReclaimer> = store.clone();
        HostRamPool::global().register_holder(Arc::downgrade(&holder));
        stores.insert((kind, source), Arc::downgrade(&store));
        Ok(store)
    }

    /// `owner` as a store, when it is one.
    pub fn of(owner: &dyn HostWeightOwner) -> Option<&Self> {
        (owner as &dyn std::any::Any).downcast_ref()
    }

    /// Whether this store holds the `kind` rows of the checkpoint `source`.
    pub fn is_for(&self, kind: &str, source: &DiskSourceStamp) -> bool {
        self.kind == kind && self.source == *source
    }

    pub fn source(&self) -> &DiskSourceStamp {
        &self.source
    }

    /// Bytes the store allocates for each row.
    pub fn row_bytes(&self) -> usize {
        self.row_len * size_of::<f32>()
    }

    /// Names the rows a run will ask for, until the plan is dropped.
    pub fn plan(&self, keys: &[u64]) -> ComputedPlan {
        let keys: Arc<[u64]> = sorted(keys).into();
        lock(&self.claims).planned.push(Arc::downgrade(&keys));
        ComputedPlan(keys)
    }

    /// Computes rows of `plan` ahead of their steps. Rows that no live plan or admission
    /// names go first. The missing rows an admission counted are then computed, and with
    /// them the others when the pool has room for those: a row computed ahead that no
    /// admission counted is a copy the run can do without, so when it does not fit, or
    /// cannot be made, its step computes it instead.
    ///
    /// `fill` is given the keys of the rows to compute, in ascending order, and a zeroed
    /// row for each.
    pub fn prepare(
        &self,
        plan: &ComputedPlan,
        mut fill: impl FnMut(&[u64], &mut [ComputedRow]) -> Result<()>,
    ) -> Result<()> {
        let mut rows = self.begin();
        let claims = self.live_claims();
        self.retain(&mut rows, |key| claims.reserves(key) || claims.plans(key));
        let missing = self.missing(&rows, &plan.0);
        let counted: Vec<u64> = missing.iter().copied().filter(|&key| claims.reserves(key)).collect();
        let optional = missing.len() - counted.len();
        let done = optional > 0
            && self.has_optional_room(optional)
            && self.compute(&mut rows, &missing, &mut fill).is_ok();
        let result = if done { Ok(()) } else { self.compute(&mut rows, &counted, &mut fill) };
        self.settle(&rows);
        result
    }

    /// The rows for `keys`, in their order, computing the ones the store lacks: a step
    /// cannot run without its rows, so nothing is asked of the pool to compute them. The
    /// store keeps a computed row that an admission counted. It keeps the others only
    /// when the pool has room for them: without it they last as long as the caller
    /// holds them. No row the store has gives way to them; the pool takes idle rows
    /// when work it admitted needs their room (`discard_cached_results`).
    ///
    /// `fill` is called at most once, with the keys of the rows to compute, in ascending
    /// order, and a zeroed row for each. When it fails, the store is as it was.
    pub fn rows(
        &self,
        keys: &[u64],
        fill: impl FnOnce(&[u64], &mut [ComputedRow]) -> Result<()>,
    ) -> Result<Vec<Arc<ComputedRow>>> {
        let mut rows = self.begin();
        let claims = self.live_claims();
        let missing = self.missing(&rows, keys);
        let uncounted: Vec<u64> =
            missing.iter().copied().filter(|&key| !claims.reserves(key)).collect();
        let room = uncounted.is_empty() || self.has_optional_room(uncounted.len());
        let result = self.compute(&mut rows, &missing, fill);
        self.settle(&rows);
        result?;
        let row = |&key| rows[&self.near(&rows, key).expect("a requested row was computed")].clone();
        let found = keys.iter().map(row).collect();
        if !room {
            for key in &uncounted {
                rows.remove(key);
            }
            self.held_bytes.fetch_sub(uncounted.len() * self.row_bytes(), Ordering::AcqRel);
        }
        Ok(found)
    }

    fn begin(&self) -> MutexGuard<'_, Rows> {
        self.last_use.store(HostRamPool::global().next_tick(), Ordering::Relaxed);
        lock(&self.rows)
    }

    fn live_claims(&self) -> LiveClaims {
        let mut claims = lock(&self.claims);
        claims.reserved.retain(|reserved| reserved.strong_count() > 0);
        claims.planned.retain(|planned| planned.strong_count() > 0);
        LiveClaims {
            reserved: claims.reserved.iter().filter_map(Weak::upgrade).collect(),
            planned: claims.planned.iter().filter_map(Weak::upgrade).collect(),
            slack: self.slack,
        }
    }

    /// The key of the row the store has for `key`: its own, or else a neighbouring one.
    fn near(&self, rows: &Rows, key: u64) -> Option<u64> {
        if rows.contains_key(&key) {
            return Some(key);
        }
        let range = key.saturating_sub(self.slack)..=key.saturating_add(self.slack);
        rows.range(range).next().map(|(&near, _)| near)
    }

    /// The keys among `keys` that the store has no row for, ascending and each once.
    fn missing(&self, rows: &Rows, keys: &[u64]) -> Vec<u64> {
        sorted(keys).into_iter().filter(|&key| self.near(rows, key).is_none()).collect()
    }

    fn has_optional_room(&self, rows: usize) -> bool {
        HostRamPool::global().admit_optional(rows.saturating_mul(self.row_bytes()), self.id)
    }

    /// Drops the rows that are not in use and that `keep` does not name. Returns their bytes.
    fn retain(&self, rows: &mut Rows, keep: impl Fn(u64) -> bool) -> usize {
        let before = rows.len();
        rows.retain(|&key, row| Arc::strong_count(row) > 1 || keep(key));
        let freed = (before - rows.len()) * self.row_bytes();
        self.held_bytes.fetch_sub(freed, Ordering::AcqRel);
        freed
    }

    /// Allocates a row for each of `missing`, has `fill` compute them and keeps them. Rows
    /// enter the store only once all of them are filled.
    fn compute(
        &self,
        rows: &mut Rows,
        missing: &[u64],
        fill: impl FnOnce(&[u64], &mut [ComputedRow]) -> Result<()>,
    ) -> Result<()> {
        if missing.is_empty() {
            return Ok(());
        }
        let mut fresh = Vec::new();
        fresh.try_reserve_exact(missing.len()).context("Could not allocate computed rows")?;
        for _ in missing {
            fresh.push(ComputedRow::alloc(self.row_len)?);
        }
        fill(missing, &mut fresh)?;
        self.held_bytes.fetch_add(fresh.len() * self.row_bytes(), Ordering::AcqRel);
        rows.extend(missing.iter().copied().zip(fresh.into_iter().map(Arc::new)));
        Ok(())
    }

    /// Has every live admission stop counting the rows the store now has.
    fn settle(&self, rows: &Rows) {
        for reserved in self.live_claims().reserved {
            reserved.settle(|key| self.near(rows, key).is_some());
        }
    }
}

impl HostWeightOwner for ComputedStore {
    fn admission_holds(&self) -> &AtomicUsize {
        &self.admission_holds
    }
}

impl HostRamReclaimer for ComputedStore {
    fn host_holder_id(&self) -> usize {
        self.id
    }
    fn last_used_tick(&self) -> u64 {
        self.last_use.load(Ordering::Relaxed)
    }
    fn is_active_in_dma(&self) -> bool {
        false
    }
    fn can_evict_to_disk(&self) -> bool {
        false
    }
    fn held_host_bytes(&self) -> usize {
        self.held_bytes.load(Ordering::Acquire)
    }
    fn registered_pinned_bytes(&self) -> usize {
        0
    }
    fn unregister_pinned_bytes(&self, _: usize) -> usize {
        0
    }
    fn evict_host_to_disk(&self, _: usize) -> usize {
        0
    }
    /// Gives up idle rows that no live admission reserved, until `target` bytes are freed.
    /// A store that is computing rows gives up none.
    fn discard_cached_results(&self, target: usize) -> usize {
        let Some(mut rows) = try_lock(&self.rows) else {
            return 0;
        };
        if self.admission_holds.load(Ordering::Acquire) != 0 {
            return 0;
        }
        let claims = self.live_claims();
        let freed = std::cell::Cell::new(0);
        self.retain(&mut rows, |key| {
            if freed.get() >= target || claims.reserves(key) {
                return true;
            }
            freed.set(freed.get() + self.row_bytes());
            false
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;
    use dinkster_hal::HostWeightHold;
    use std::cell::RefCell;

    const ROW_LEN: usize = 1024;
    const ROW: usize = ROW_LEN * size_of::<f32>();

    /// The pool is the process's. A test takes it in turn and measures against a cap of
    /// its own, `room` bytes above what is held, with the machine's memory left out.
    struct PoolTurn {
        pool: &'static HostRamPool,
        held: usize,
        required: usize,
        _turn: MutexGuard<'static, ()>,
    }

    impl PoolTurn {
        fn with_room(room: usize) -> Self {
            let turn = dinkster_hal::device_test_guard();
            let pool = HostRamPool::global();
            pool.set_high_ram(true);
            let turn = Self { pool, held: pool.held_bytes(), required: pool.required_bytes(), _turn: turn };
            turn.set_room(room);
            turn
        }

        fn set_room(&self, room: usize) {
            // A cap of nothing is no cap, so a pool that holds nothing is capped at one byte.
            let cap = self.pool.held_bytes().saturating_add(room).max(1);
            self.pool.set_explicit_cap_bytes(Some(cap));
        }

        /// Bytes held and bytes required beyond what there was when the turn began.
        fn grown(&self) -> (usize, usize) {
            (self.pool.held_bytes() - self.held, self.pool.required_bytes() - self.required)
        }
    }

    impl Drop for PoolTurn {
        fn drop(&mut self) {
            self.pool.set_explicit_cap_bytes(None);
            self.pool.set_high_ram(false);
        }
    }

    /// A store of this test's own: `kind` tells it from the other tests' stores of the
    /// same file.
    fn store(kind: &'static str) -> Arc<ComputedStore> {
        ComputedStore::shared(kind, &std::env::current_exe().unwrap(), ROW_LEN, 1).unwrap()
    }

    fn owner(store: &Arc<ComputedStore>) -> Arc<dyn HostWeightOwner> {
        store.clone()
    }

    /// A fill that writes each row's key into the row and records the keys of every call.
    fn recording(calls: &RefCell<Vec<Vec<u64>>>) -> impl FnMut(&[u64], &mut [ComputedRow]) -> Result<()> + '_ {
        |keys, rows| {
            calls.borrow_mut().push(keys.to_vec());
            for (key, row) in keys.iter().zip(rows) {
                assert!(row.len() == ROW_LEN && row.iter().all(|&value| value == 0.0));
                row[0] = *key as f32;
            }
            Ok(())
        }
    }

    fn unasked(_: &[u64], _: &mut [ComputedRow]) -> Result<()> {
        panic!("a row the store has was computed again")
    }

    #[test]
    fn one_store_serves_a_checkpoint_and_computes_a_row_once_for_everyone_who_asks() {
        let _turn = PoolTurn::with_room(usize::MAX / 2);
        let first = store("rows computed once");
        let second = store("rows computed once");
        assert!(Arc::ptr_eq(&first, &second));
        assert!(!Arc::ptr_eq(&first, &store("rows of another kind")));
        // The layout of a checkpoint's rows is one fact: a second one is refused.
        let file = std::env::current_exe().unwrap();
        assert!(ComputedStore::shared("rows computed once", &file, ROW_LEN + 1, 1).is_err());

        let calls = RefCell::new(Vec::new());
        let _plan = first.plan(&[10, 30]);
        let (asking, asked) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let rows = first
                .rows(&[30, 10, 30], |keys, rows| {
                    // Another caller that asks for these rows while they are computed
                    // waits for them: it cannot look, and the pool cannot take any.
                    assert!(try_lock(&second.rows).is_none());
                    assert_eq!(second.discard_cached_results(usize::MAX), 0);
                    let second = &second;
                    scope.spawn(move || {
                        asking.send(()).unwrap();
                        let row = second.rows(&[10], unasked).unwrap().remove(0);
                        assert_eq!(row[0], 10.0);
                    });
                    asked.recv().unwrap();
                    recording(&calls)(keys, rows)
                })
                .unwrap();
            assert_eq!(*calls.borrow(), [vec![10, 30]]);
            assert_eq!(rows.iter().map(|row| row[0]).collect::<Vec<_>>(), [30.0, 10.0, 30.0]);
            assert!(Arc::ptr_eq(&rows[0], &rows[2]));
        });
        // A neighbouring key names the row that is there, and a key further off does not.
        let near = first.rows(&[11, 29], unasked).unwrap();
        assert_eq!((near[0][0], near[1][0]), (10.0, 30.0));
        first.rows(&[12], recording(&calls)).unwrap();
        assert_eq!(calls.borrow().last().unwrap(), &[12]);
        first.rows(&[10, 30], unasked).unwrap();
    }

    #[test]
    fn the_store_allocates_rows_of_the_declared_layout_and_refuses_a_call_that_counted_another() {
        let turn = PoolTurn::with_room(usize::MAX / 2);
        let store = store("rows of the declared layout");
        let calls = RefCell::new(Vec::new());
        let rows = store.rows(&[10, 50, 90], recording(&calls)).unwrap();
        assert!(rows.iter().all(|row| size_of_val(&***row) == store.row_bytes()));
        assert_eq!((store.held_host_bytes(), turn.grown().0), (3 * ROW, 3 * ROW));

        let wrong = ComputedReservation::new(&[10, 50], ROW + 4);
        assert!(wrong.attach(&owner(&store)).is_err());
        // The refused reservation protects nothing.
        drop(rows);
        assert_eq!(store.discard_cached_results(usize::MAX), 3 * ROW);
        assert_eq!(turn.grown().0, 0);
    }

    #[test]
    fn competing_calls_keep_the_rows_each_was_admitted_with_and_release_only_their_own() {
        // No room for an optional copy: whatever is computed ahead was counted by an admission.
        let turn = PoolTurn::with_room(0);
        let store = store("rows of competing calls");
        let calls = RefCell::new(Vec::new());
        let admitted = |keys: &[u64]| {
            let reservation = ComputedReservation::new(keys, ROW);
            reservation.attach(&owner(&store)).unwrap();
            let required = Arc::new(turn.pool.admit_required(reservation.missing_bytes()));
            reservation.fund(&required);
            (reservation, required)
        };
        let (first, first_required) = admitted(&[10, 20]);
        let (second, second_required) = admitted(&[20, 30]);
        // Both calls were admitted before either ran, so both counted the row they share.
        assert_eq!((first_required.bytes(), second_required.bytes()), (2 * ROW, 2 * ROW));

        let first_plan = store.plan(&[10, 20]);
        store.prepare(&first_plan, recording(&calls)).unwrap();
        // The shared row is allocated once and stops counting for both calls.
        assert_eq!((first_required.bytes(), second_required.bytes()), (0, ROW));
        assert_eq!(turn.grown(), (2 * ROW, ROW));
        let second_plan = store.plan(&[20, 30]);
        store.prepare(&second_plan, recording(&calls)).unwrap();
        assert_eq!(*calls.borrow(), [vec![10, 20], vec![30]]);
        assert_eq!(turn.grown(), (3 * ROW, 0));

        // The first call's model moves to another schedule. Nothing was admitted for it,
        // so nothing of it is computed ahead, and the rows both calls reserved stay
        // through that change and through the pool asking for everything.
        drop(first_plan);
        let changed = store.plan(&[40, 50]);
        store.prepare(&changed, recording(&calls)).unwrap();
        assert_eq!(calls.borrow().len(), 2);
        assert_eq!(store.discard_cached_results(usize::MAX), 0);
        assert_eq!(store.held_host_bytes(), 3 * ROW);

        // Each call takes its own reservation away: the shared row outlives the first.
        drop((first, first_required));
        assert_eq!(store.discard_cached_results(usize::MAX), ROW);
        store.rows(&[20, 30], unasked).unwrap();
        drop((second, second_required, second_plan));
        assert_eq!(store.discard_cached_results(usize::MAX), 2 * ROW);
        assert_eq!(turn.grown(), (0, 0));
    }

    #[test]
    fn a_run_whose_optional_rows_are_refused_or_cannot_be_made_still_gets_each_steps_rows() {
        let turn = PoolTurn::with_room(0);
        let store = store("rows the pool has no room for");
        let calls = RefCell::new(Vec::new());
        let plan = store.plan(&[10, 50, 90]);
        // The pool has no room: nothing is computed ahead.
        store.prepare(&plan, recording(&calls)).unwrap();
        assert!(calls.borrow().is_empty());
        // Each step computes its own row, which lasts as long as the step holds it.
        for key in [10, 50, 90] {
            let row = store.rows(&[key], recording(&calls)).unwrap().remove(0);
            assert_eq!(row[0], key as f32);
            assert_eq!((store.held_host_bytes(), turn.grown().0), (0, ROW));
            drop(row);
            assert_eq!(turn.grown().0, 0);
        }
        assert_eq!(*calls.borrow(), [vec![10], vec![50], vec![90]]);

        // With room, a fill that cannot make the rows ahead of their steps is passed over,
        // and leaves nothing behind.
        turn.set_room(usize::MAX / 2);
        let tried = std::cell::Cell::new(0);
        store
            .prepare(&plan, |keys, _| {
                tried.set(keys.len());
                bail!("no memory for {} rows at once", keys.len())
            })
            .unwrap();
        assert_eq!((tried.get(), store.held_host_bytes(), turn.grown().0), (3, 0, 0));
        // With room, a step's row stays, and so do the rows computed ahead of their steps.
        assert_eq!(store.rows(&[50], recording(&calls)).unwrap()[0][0], 50.0);
        store.prepare(&plan, recording(&calls)).unwrap();
        assert_eq!(calls.borrow().last().unwrap(), &[10, 90]);
        store.rows(&[10, 50, 90], unasked).unwrap();
        assert_eq!(store.held_host_bytes(), 3 * ROW);
    }

    #[test]
    fn rows_that_no_run_named_stay_while_the_pool_has_room_and_only_as_many_as_fit() {
        let turn = PoolTurn::with_room(2 * ROW);
        let store = store("rows no run named");
        let calls = RefCell::new(Vec::new());
        // A caller that names no run ahead asks for one row at a time, twice over.
        for _ in 0..2 {
            for key in [10, 50, 90] {
                assert_eq!(store.rows(&[key], recording(&calls)).unwrap()[0][0], key as f32);
            }
        }
        // The first two rows fit and are computed once. The third never fits beside
        // them, and they do not give way to it.
        assert_eq!(*calls.borrow(), [vec![10], vec![50], vec![90], vec![90]]);
        assert_eq!((store.held_host_bytes(), turn.grown()), (2 * ROW, (2 * ROW, 0)));
        assert_eq!(store.discard_cached_results(usize::MAX), 2 * ROW);
    }

    #[test]
    fn a_row_that_cannot_be_allocated_fails_its_step_and_only_passes_over_a_copy_made_ahead() {
        let turn = PoolTurn::with_room(usize::MAX / 2);
        // No system has this much memory for one row.
        let file = std::env::current_exe().unwrap();
        let huge = ComputedStore::shared("rows too long to allocate", &file, 1 << 58, 0).unwrap();
        let plan = huge.plan(&[10, 20]);
        huge.prepare(&plan, unasked).unwrap();
        let error = huge.rows(&[10], unasked).err().unwrap().to_string();
        assert!(error.contains("Could not allocate a computed row"), "{error}");
        assert_eq!((huge.held_host_bytes(), turn.grown().0), (0, 0));
    }

    #[test]
    fn a_fill_that_fails_or_panics_leaves_the_store_and_the_admission_as_they_were() {
        let turn = PoolTurn::with_room(0);
        let store = store("rows whose fill fails");
        let calls = RefCell::new(Vec::new());
        let reservation = ComputedReservation::new(&[10, 20], ROW);
        reservation.attach(&owner(&store)).unwrap();
        let required = Arc::new(turn.pool.admit_required(reservation.missing_bytes()));
        reservation.fund(&required);
        let kept = store.rows(&[10], recording(&calls)).unwrap().remove(0);
        assert_eq!(turn.grown(), (ROW, ROW));

        assert!(store.rows(&[10, 20], |_, _| bail!("the checkpoint changed")).is_err());
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = store.rows(&[20], |_, rows| {
                rows[0][0] = 7.0;
                panic!("the fill panicked")
            });
        }));
        assert!(panicked.is_err());
        // The row that was there is the same row, and no byte of the failed ones is counted.
        assert_eq!(turn.grown(), (ROW, ROW));
        assert!(Arc::ptr_eq(&kept, &store.rows(&[10], unasked).unwrap()[0]));
        // The store computes the row for the next caller, from zeroed memory again. Of the
        // rows that call computes, it keeps the one the admission counted.
        assert_eq!(store.rows(&[20, 60], recording(&calls)).unwrap()[0][0], 20.0);
        assert_eq!((store.held_host_bytes(), turn.grown()), (2 * ROW, (2 * ROW, 0)));
    }

    #[test]
    fn a_cancelled_call_gives_back_what_it_was_admitted_with_and_leaves_rows_in_use() {
        let turn = PoolTurn::with_room(0);
        let store = store("rows of a cancelled call");
        let calls = RefCell::new(Vec::new());
        let reservation = ComputedReservation::new(&[10, 20, 30], ROW);
        reservation.attach(&owner(&store)).unwrap();
        let required = Arc::new(turn.pool.admit_required(reservation.missing_bytes()));
        reservation.fund(&required);
        let plan = store.plan(&[10, 20, 30]);
        store.prepare(&plan, recording(&calls)).unwrap();
        // The call is cancelled while a step still reads one of its rows.
        let in_use = store.rows(&[20], unasked).unwrap().remove(0);
        assert_eq!(turn.grown(), (3 * ROW, 0));
        drop((reservation, required, plan));
        assert_eq!(turn.grown(), (3 * ROW, 0));
        // Its rows are optional copies now: the next required work takes the idle ones.
        let next = turn.pool.admit_required(2 * ROW);
        assert_eq!(turn.grown(), (ROW, 2 * ROW));
        assert_eq!(in_use[0], 20.0);
        drop(next);
        drop(in_use);
        assert_eq!(store.discard_cached_results(usize::MAX), ROW);
        assert_eq!(turn.grown(), (0, 0));
    }

    #[test]
    fn a_call_admitted_before_its_model_loaded_reserves_once_and_counts_only_rows_no_one_has() {
        let turn = PoolTurn::with_room(8 * ROW);
        let store = store("rows reserved before the model loaded");
        let twin = store_twin();
        let calls = RefCell::new(Vec::new());
        // Another call's run computed one of the rows before this call's model loaded.
        store.rows(&[20], recording(&calls)).unwrap();
        let reservation = ComputedReservation::new(&[10, 20, 20, 30], ROW);
        assert_eq!(reservation.missing_bytes(), 3 * ROW);
        let required = Arc::new(turn.pool.admit_required(reservation.missing_bytes()));
        reservation.fund(&required);
        // Told of the store twice, and then of another: one reservation, on the first.
        for told in [&store, &store, &twin] {
            reservation.attach(&owner(told)).unwrap();
        }
        assert_eq!(lock(&store.claims).reserved.len(), 1);
        assert!(lock(&twin.claims).reserved.is_empty());
        assert_eq!((reservation.missing_bytes(), required.bytes()), (2 * ROW, 2 * ROW));
        // The row that was there is the call's to keep, like the ones it has yet to compute.
        assert_eq!(store.discard_cached_results(usize::MAX), 0);
        store.rows(&[10, 20, 30], recording(&calls)).unwrap();
        assert_eq!((calls.borrow().last().unwrap().as_slice(), required.bytes()), (&[10, 30][..], 0));
        drop(reservation);
        assert_eq!(store.discard_cached_results(usize::MAX), 3 * ROW);
    }

    fn store_twin() -> Arc<ComputedStore> {
        store("rows of a twin store")
    }

    #[test]
    fn memory_pressure_takes_idle_rows_that_nothing_reserved_holds_or_uses() {
        let turn = PoolTurn::with_room(usize::MAX / 2);
        let store = store("rows under pressure");
        let calls = RefCell::new(Vec::new());
        let plan = store.plan(&[10, 20, 30, 40]);
        store.prepare(&plan, recording(&calls)).unwrap();
        assert_eq!(*calls.borrow(), [vec![10, 20, 30, 40]]);
        let reservation = ComputedReservation::new(&[10], ROW);
        reservation.attach(&owner(&store)).unwrap();
        assert_eq!(reservation.missing_bytes(), 0);
        let in_use = store.rows(&[20], unasked).unwrap().remove(0);

        // A weight hold on the store keeps every row, as it keeps any owner's copies.
        let mut hold = HostWeightHold::default();
        assert_eq!(hold.protect(&owner(&store)), 4 * ROW);
        assert_eq!(store.discard_cached_results(usize::MAX), 0);
        drop(hold);

        // Required work that does not fit makes the idle planned rows give way, through
        // the pool, and only as many as it asks for.
        assert_eq!(store.discard_cached_results(1), ROW);
        turn.set_room(0);
        let required = turn.pool.admit_required(ROW);
        assert_eq!(store.held_host_bytes(), 2 * ROW);
        assert_eq!(store.discard_cached_results(usize::MAX), 0);
        let left = store.rows(&[10, 20], unasked).unwrap();
        assert!(Arc::ptr_eq(&left[1], &in_use));
        drop((required, reservation, left, in_use, plan));
        assert_eq!(store.discard_cached_results(usize::MAX), 2 * ROW);
        assert_eq!(turn.grown(), (0, 0));
    }
}
