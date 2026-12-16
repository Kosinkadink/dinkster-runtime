//! The threads CPU kernels run on.
//!
//! A language model makes a few hundred kernel calls for each token, most of them tens of
//! microseconds of work over weights that do not fit the caches, so two things decide how
//! fast it runs: what a call pays to reach the other threads, and whether a thread reads the
//! same weights it read for the last token.
//!
//! A call is `tasks` indices. Each thread owns a share of them that depends only on the
//! number of tasks and of threads, so a kernel that gives each task a run of rows has every
//! thread multiply the same rows of a matrix every time, and those rows stay in that core's
//! caches. Reading a cache line that another core read last is several times slower than
//! reading one's own or one from memory (measured on a 64-core Zen 3: 50 to 80 GB/s against
//! 147 GB/s over 1.2 GB of weights, and 50 against 260 GB/s over 400 MB).
//!
//! The threads keep looking for the next call for `IDLE_SPIN` after their last one, and a
//! call that arrives in that time is picked up within the time it takes to load one cache
//! line. A thread that finds nothing for that long sleeps until the next call.
//!
//! A thread that has finished its share helps the others, since a thread that shares its
//! core, or has lost it, would otherwise hold the whole call up. In `parallel_for` it takes
//! only the tasks its two neighbours have not reached although they have begun, which leaves
//! an even call alone: a neighbour that keeps pace has taken its last task by then. Once the
//! call has run `STEAL_AFTER` longer than the thread's own share took, which a thread that
//! was asleep causes, it takes whatever is left anywhere. In `parallel_for_balanced`, for
//! work that does not gain from a thread keeping its tasks, it does that at once.
//!
//! On Linux each worker thread is kept to the cores of one last-level cache, an equal run
//! of the threads on each cache (`DK_CPU_SPREAD=0` leaves them where the system puts them). Each cache's cores have a limited share of the memory bandwidth, and left alone
//! the system gathers fewer threads than cores onto a few caches: 16 threads on 2 of this
//! machine's 8 caches read 57 GB/s, and 2 on each read 122 GB/s. The calling thread is not
//! the backend's to place and stays where it is.

use crate::BackendKind;
use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a thread looks for work after its last call before it sleeps.
const IDLE_SPIN: Duration = Duration::from_millis(2);
/// How long after finishing its own share a thread leaves the other shares alone, at least.
const STEAL_AFTER: Duration = Duration::from_micros(200);
/// Looks for work between two readings of the clock while idle.
const LOOKS_PER_CLOCK: u32 = 512;

/// The most tasks one call may have.
pub const MAX_TASKS: usize = (1 << 31) - 1;

/// Set in a share nobody has taken a task of.
const UNTOUCHED: u64 = 1 << 63;

type Call = unsafe fn(*const (), usize);

/// What every idle thread reads and only a new call writes.
#[repr(align(128))]
struct Published {
    /// The number of calls made. A thread that reads a number it has not seen has a call
    /// to look at.
    calls: AtomicU64,
    call: AtomicUsize,
    ctx: AtomicUsize,
    /// Whether the current call is one of `parallel_for_balanced`.
    balanced: AtomicBool,
}

/// One thread's share of the current call, on a cache line of its own.
#[repr(align(128))]
struct Share {
    /// The tasks of the share nobody has taken: the next one in the low half and the one
    /// after the last in the high half, under `UNTOUCHED`. A task is taken by adding one to
    /// this word, and clearing `UNTOUCHED`, while it is the word that was read.
    left: AtomicU64,
}

/// Tasks of the current call that have not returned, written by each thread once it has
/// run its share.
#[repr(align(128))]
struct Pending(AtomicUsize);

struct Workers {
    published: Published,
    shares: Box<[Share]>,
    pending: Pending,
    /// Whether a task panicked during the current call.
    panicked: AtomicBool,
    sleepers: AtomicUsize,
    sleep_lock: Mutex<()>,
    wake: Condvar,
    /// Held by the thread whose call is running: one call at a time.
    caller: Mutex<()>,
}

thread_local! {
    /// Whether this thread is running a task, or is a worker: a call made from inside a
    /// task runs on the thread that made it.
    static IN_TASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Workers {
    /// Takes one task of share `share`, if any is left, and with `begun` only if a task of
    /// the share has been taken before. The task belongs to the call that is current when
    /// it is taken, whichever call the taker last saw, and that call does not return before
    /// the task does.
    #[inline]
    fn take(&self, share: usize, begun: bool) -> Option<usize> {
        let left = &self.shares[share].left;
        let mut word = left.load(Ordering::Acquire);
        loop {
            let (next, end) = (word as u32, ((word & !UNTOUCHED) >> 32) as u32);
            if next >= end || (begun && word & UNTOUCHED != 0) {
                return None;
            }
            match left.compare_exchange_weak(word, (word & !UNTOUCHED) + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(next as usize),
                Err(now) => word = now,
            }
        }
    }

    /// Runs task `index` of the current call, which this thread has taken, and returns
    /// what it panicked with, if it did.
    #[inline]
    fn run_task(&self, index: usize) -> Option<Box<dyn Any + Send>> {
        // `run` stored these before it stored the share the task came from.
        let call = self.published.call.load(Ordering::Acquire);
        let ctx = self.published.ctx.load(Ordering::Acquire) as *const ();
        // SAFETY: `call` was stored from a `Call` by `run`, whose caller keeps `ctx` alive
        // until `pending` is zero, which it is not before this task is counted.
        let call = unsafe { std::mem::transmute::<usize, Call>(call) };
        std::panic::catch_unwind(|| unsafe { call(ctx, index) }).err()
    }

    /// Runs what is left of share `share`, with `begun` only if a task of it has been taken
    /// before, and counts it as returned. Returns the first panic of its tasks, which the
    /// call also learns of through `panicked`.
    fn run_share(&self, share: usize, begun: bool) -> Option<Box<dyn Any + Send>> {
        let mut ran = 0;
        let mut panic = None;
        while let Some(index) = self.take(share, begun) {
            let result = self.run_task(index);
            panic = panic.or(result);
            ran += 1;
        }
        if panic.is_some() {
            self.panicked.store(true, Ordering::Release);
        }
        if ran > 0 {
            self.pending.0.fetch_sub(ran, Ordering::Release);
        }
        panic
    }

    /// Runs every task left in any share, the shares after `share` first.
    fn run_all_shares(&self, share: usize) -> Option<Box<dyn Any + Send>> {
        let threads = self.shares.len();
        let mut panic = None;
        for other in 1..=threads {
            let result = self.run_share((share + other) % threads, false);
            panic = panic.or(result);
        }
        panic
    }

    /// Runs share `share` and then helps the others as the kind of call allows before any
    /// time has passed.
    fn run_own_share_and_help(&self, share: usize) -> Option<Box<dyn Any + Send>> {
        let mut panic = self.run_share(share, false);
        let result = if self.published.balanced.load(Ordering::Acquire) {
            self.run_all_shares(share)
        } else {
            let threads = self.shares.len();
            let after = self.run_share((share + 1) % threads, true);
            after.or(self.run_share((share + threads - 1) % threads, true))
        };
        panic = panic.or(result);
        panic
    }

    fn worker(&'static self, share: usize) {
        crate::vtable::bind_thread_backend_kind(BackendKind::Cpu);
        IN_TASK.with(|f| f.set(true));
        let mut seen = 0u64;
        let mut looks = 0u32;
        let mut idle_since = Instant::now();
        loop {
            let calls = self.published.calls.load(Ordering::Acquire);
            if calls != seen {
                seen = calls;
                let began = Instant::now();
                drop(self.run_own_share_and_help(share));
                // Until the next call, or until this one has run long enough for a thread
                // to be holding it up.
                let own = began.elapsed();
                let steal_at = own + own.max(STEAL_AFTER);
                looks = 0;
                while self.published.calls.load(Ordering::Acquire) == seen {
                    looks += 1;
                    if looks % LOOKS_PER_CLOCK == 0 && began.elapsed() >= steal_at {
                        drop(self.run_all_shares(share));
                        break;
                    }
                    std::hint::spin_loop();
                }
                looks = 0;
                continue;
            }
            if looks == 0 {
                idle_since = Instant::now();
            }
            looks += 1;
            if looks % LOOKS_PER_CLOCK != 0 || idle_since.elapsed() < IDLE_SPIN {
                std::hint::spin_loop();
                continue;
            }
            let guard = self.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            // `run` publishes its call and then reads `sleepers`, so either this sees the
            // call or `run` sees this sleeper and takes `sleep_lock` to wake it.
            if self.published.calls.load(Ordering::SeqCst) == seen {
                drop(self.wake.wait(guard).unwrap_or_else(|e| e.into_inner()));
            }
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
            looks = 0;
        }
    }

    fn run(&self, tasks: usize, balanced: bool, call: Call, ctx: *const ()) {
        let _one_call = self.caller.lock().unwrap_or_else(|e| e.into_inner());
        let threads = self.shares.len();
        self.panicked.store(false, Ordering::Relaxed);
        self.published.call.store(call as usize, Ordering::Relaxed);
        self.published.ctx.store(ctx as usize, Ordering::Relaxed);
        self.published.balanced.store(balanced, Ordering::Relaxed);
        self.pending.0.store(tasks, Ordering::Relaxed);
        // Every share is empty here: the last call returned. A thread still looking at that
        // call may take a task of this one as soon as its share is stored, which is why
        // what a task reads is stored first.
        let share = |from: usize, to: usize| UNTOUCHED | ((to as u64) << 32) | from as u64;
        if tasks >= threads {
            for (t, s) in self.shares.iter().enumerate() {
                s.left.store(share(t * tasks / threads, (t + 1) * tasks / threads), Ordering::Release);
            }
        } else {
            // Fewer tasks than threads: one each for threads spread over all of them.
            for task in 0..tasks {
                self.shares[task * threads / tasks].left.store(share(task, task + 1), Ordering::Release);
            }
        }
        self.published.calls.fetch_add(1, Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }

        // The caller is thread 0. No task unwinds through this frame, which the tasks borrow
        // from: a panic is kept until all of them have returned.
        IN_TASK.with(|f| f.set(true));
        let began = Instant::now();
        let mut panic = self.run_own_share_and_help(0);
        let own = began.elapsed();
        let mut steal_at = own + own.max(STEAL_AFTER);
        let mut looks = 0u32;
        while self.pending.0.load(Ordering::Acquire) != 0 {
            looks += 1;
            if looks % LOOKS_PER_CLOCK == 0 && began.elapsed() >= steal_at {
                let result = self.run_all_shares(0);
                panic = panic.or(result);
                steal_at += own.max(STEAL_AFTER);
            }
            std::hint::spin_loop();
        }
        IN_TASK.with(|f| f.set(false));
        if let Some(panic) = panic {
            std::panic::resume_unwind(panic);
        }
        if self.panicked.load(Ordering::Acquire) {
            panic!("a CPU kernel task panicked on a worker thread");
        }
    }
}

/// The cores of each last-level cache, for keeping threads spread over them.
#[cfg(target_os = "linux")]
mod spread {
    extern "C" {
        fn sched_getaffinity(pid: i32, bytes: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, bytes: usize, mask: *const u64) -> i32;
    }

    /// A set of processors, a bit each: enough for 4096.
    pub(super) type Cpus = [u64; 64];

    /// The processors a list such as `8-15,72-79` names.
    pub(super) fn parse_list(list: &str) -> Cpus {
        let mut cpus = [0u64; 64];
        for part in list.trim().split(',') {
            let (from, to) = part.split_once('-').unwrap_or((part, part));
            let (Ok(from), Ok(to)) = (from.trim().parse::<usize>(), to.trim().parse::<usize>()) else {
                continue;
            };
            for cpu in from..=to.min(64 * 64 - 1) {
                cpus[cpu / 64] |= 1 << (cpu % 64);
            }
        }
        cpus
    }

    /// The processors this process may run on, grouped by the last-level cache they share,
    /// in order of each group's first processor. Empty where there are not several groups
    /// or the system does not say.
    pub(super) fn cache_domains() -> Vec<Cpus> {
        if std::env::var("DK_CPU_SPREAD").is_ok_and(|v| v.trim() == "0") {
            return Vec::new();
        }
        let mut allowed = [0u64; 64];
        // SAFETY: the mask is `size_of_val(&allowed)` bytes.
        if unsafe { sched_getaffinity(0, std::mem::size_of_val(&allowed), allowed.as_mut_ptr()) } != 0 {
            return Vec::new();
        }
        let mut domains: Vec<Cpus> = Vec::new();
        for cpu in 0..64 * 64 {
            if allowed[cpu / 64] >> (cpu % 64) & 1 == 0 || domains.iter().any(|d| d[cpu / 64] >> (cpu % 64) & 1 == 1) {
                continue;
            }
            let shared = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            let Ok(list) = std::fs::read_to_string(shared) else {
                return Vec::new();
            };
            let mut domain = parse_list(&list);
            for (d, a) in domain.iter_mut().zip(&allowed) {
                *d &= a;
            }
            domains.push(domain);
        }
        if domains.len() < 2 {
            domains.clear();
        }
        domains
    }

    /// Keeps the calling thread on `cpus` from now on.
    pub(super) fn keep_this_thread_on(cpus: &Cpus) {
        // SAFETY: the mask is `size_of_val(cpus)` bytes. A refusal leaves the thread free.
        unsafe { sched_setaffinity(0, std::mem::size_of_val(cpus), cpus.as_ptr()) };
    }
}

fn workers() -> &'static Workers {
    static WORKERS: OnceLock<Workers> = OnceLock::new();
    static STARTED: OnceLock<()> = OnceLock::new();
    let workers = WORKERS.get_or_init(|| {
        let threads = std::env::var("DK_CPU_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(super::physical_cores);
        Workers {
            published: Published {
                calls: AtomicU64::new(0),
                call: AtomicUsize::new(0),
                ctx: AtomicUsize::new(0),
                balanced: AtomicBool::new(false),
            },
            shares: (0..threads).map(|_| Share { left: AtomicU64::new(0) }).collect(),
            pending: Pending(AtomicUsize::new(0)),
            panicked: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            sleep_lock: Mutex::new(()),
            wake: Condvar::new(),
            caller: Mutex::new(()),
        }
    });
    STARTED.get_or_init(|| {
        #[cfg(target_os = "linux")]
        let domains = spread::cache_domains();
        let threads = workers.shares.len();
        for share in 1..threads {
            // Neighbouring threads share a cache, so a call of fewer tasks than threads,
            // which goes to threads spaced evenly, still reaches every cache.
            #[cfg(target_os = "linux")]
            let domain = (!domains.is_empty()).then(|| domains[share * domains.len() / threads]);
            std::thread::Builder::new()
                .name(format!("dk-cpu-{share}"))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(domain) = &domain {
                        spread::keep_this_thread_on(domain);
                    }
                    workers.worker(share)
                })
                .expect("starting the CPU backend's threads");
        }
    });
    workers
}

/// The threads CPU kernels run on, the calling thread included: one per physical core, or
/// `DK_CPU_THREADS` of them.
pub fn num_threads() -> usize {
    workers().shares.len()
}

/// Runs `body(i)` for every `i` in `0..tasks` on the CPU backend's threads and returns when
/// all have returned. Thread `t` of `n` runs tasks `t * tasks / n` up to
/// `(t + 1) * tasks / n`, the calling thread as thread 0, unless a thread falls behind and
/// others run its tasks for it. A call made from inside a task, and one of a single task,
/// runs on the calling thread. A task that panics panics the call once every task has
/// returned.
pub fn parallel_for(tasks: usize, body: &(dyn Fn(usize) + Sync)) {
    run(tasks, false, body)
}

/// `parallel_for` for tasks that run as fast on one thread as on another: a thread that has
/// run its own takes any that are left, so the call takes no longer than its threads
/// together need.
pub fn parallel_for_balanced(tasks: usize, body: &(dyn Fn(usize) + Sync)) {
    run(tasks, true, body)
}

fn run(tasks: usize, balanced: bool, body: &(dyn Fn(usize) + Sync)) {
    unsafe fn call(ctx: *const (), index: usize) {
        let body = &*(ctx as *const &(dyn Fn(usize) + Sync));
        body(index)
    }
    assert!(tasks <= MAX_TASKS, "a CPU kernel call of {tasks} tasks");
    let workers = workers();
    if tasks <= 1 || workers.shares.len() == 1 || IN_TASK.with(|f| f.get()) {
        for i in 0..tasks {
            body(i);
        }
        return;
    }
    workers.run(tasks, balanced, call, &body as *const &(dyn Fn(usize) + Sync) as *const ());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A processor list of single numbers and ranges names exactly those processors.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_processor_list_names_its_ranges_and_single_processors() {
        let cpus = spread::parse_list("8-15,72-79,130\n");
        let named: Vec<usize> = (0..64 * 64).filter(|c| cpus[c / 64] >> (c % 64) & 1 == 1).collect();
        assert_eq!(named, (8..=15).chain(72..=79).chain([130]).collect::<Vec<_>>());
    }

    /// Every task of a call runs exactly once, over many calls that follow each other
    /// closely and calls that come after the threads have gone to sleep.
    #[test]
    fn every_task_runs_once_whether_the_threads_are_awake_or_asleep() {
        for round in 0..3 {
            for tasks in [2usize, 3, 17, 64, 1000] {
                for _ in 0..200 {
                    let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                    let count = |i: usize| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    };
                    if tasks % 2 == 0 {
                        parallel_for(tasks, &count);
                    } else {
                        parallel_for_balanced(tasks, &count);
                    }
                    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "tasks={tasks}");
                }
            }
            if round < 2 {
                std::thread::sleep(4 * IDLE_SPIN);
            }
        }
    }

    /// A call made from inside a task runs where it is made, and calls from several threads
    /// at once each run whole.
    #[test]
    fn calls_nest_and_calls_from_several_threads_each_run_whole() {
        let total = AtomicUsize::new(0);
        parallel_for(8, &|_| {
            parallel_for(8, &|_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 64);

        let total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..100 {
                        parallel_for(32, &|_| {
                            total.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Ordering::Relaxed), 4 * 100 * 32);
    }

    /// A task that panics on any thread panics the call after its other tasks have
    /// returned, and the threads take the next call.
    #[test]
    fn a_panicking_task_panics_the_call_and_leaves_the_threads_usable() {
        let ran = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parallel_for(64, &|i| {
                ran.fetch_add(1, Ordering::Relaxed);
                if i % 7 == 3 {
                    panic!("task {i}");
                }
            });
        }));
        assert!(result.is_err());
        assert_eq!(ran.load(Ordering::Relaxed), 64);
        let total = AtomicUsize::new(0);
        parallel_for(64, &|_| {
            total.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 64);
    }
}
