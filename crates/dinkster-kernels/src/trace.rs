//! Records which kernel entries a run calls.
//!
//! With `DK_KERNEL_TRACE=<path>` set, every dispatch wrapper in this crate notes its entry
//! name, and the file at `<path>` always holds the sorted names called so far, one per line.
//! `record()` turns the same recording on from code, without a file.
//! A backend that implements part of `KernelVtable` is written against this list: the
//! entries a model reaches on a backend that has them all.
//!
//! With `DK_KERNEL_TIMES=<path>` set, the file at `<path>` holds a line for each entry name:
//! its calls, and the nanoseconds from each of them to the next entry called on the same
//! thread. That is where a model's time goes on a backend whose entries return when their
//! work is done, which is the CPU backend. A process that holds two copies of this crate, a
//! program and a library it loads, has two recordings; the file keeps the one with more
//! entry names.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;

const UNKNOWN: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
static RECORD_WITHOUT_FILE: AtomicBool = AtomicBool::new(false);
static CALLED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// Records kernel entry names from now on, whether or not `DK_KERNEL_TRACE` names a file.
pub fn record() {
    RECORD_WITHOUT_FILE.store(true, Ordering::Relaxed);
    STATE.store(ON, Ordering::Relaxed);
}

/// Notes a call of the kernel entry `name`. One relaxed load when recording is off.
#[inline(always)]
pub(crate) fn note(name: &'static str) {
    if STATE.load(Ordering::Relaxed) != OFF {
        note_slow(name);
    }
    if TIMES.load(Ordering::Relaxed) != OFF {
        time_slow(name);
    }
}

static TIMES: AtomicU8 = AtomicU8::new(UNKNOWN);
static TOTALS: Mutex<std::collections::BTreeMap<&'static str, (u64, u64)>> =
    Mutex::new(std::collections::BTreeMap::new());
thread_local! {
    static LAST: std::cell::Cell<Option<(&'static str, std::time::Instant)>> = const { std::cell::Cell::new(None) };
    static DUMPED: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

/// Starts the time of `name` on this thread, as a kernel entry's call does: with
/// `DK_KERNEL_TIMES=<path>` the file holds, for each name, its calls and the nanoseconds from
/// each call to the next one on the same thread. Meaningful where entries run to completion,
/// which is the CPU backend.
pub fn mark(name: &'static str) {
    if TIMES.load(Ordering::Relaxed) != OFF {
        time_slow(name);
    }
}

#[cold]
fn time_slow(name: &'static str) {
    let Some(path) = std::env::var_os("DK_KERNEL_TIMES").filter(|p| !p.is_empty()) else {
        TIMES.store(OFF, Ordering::Relaxed);
        return;
    };
    if TIMES.swap(ON, Ordering::Relaxed) != ON {
        // A recording starts from an empty file, not from what an earlier run left there.
        let _ = std::fs::write(&path, "");
    }
    let now = std::time::Instant::now();
    if let Some((prev, t0)) = LAST.with(|l| l.replace(Some((name, now)))) {
        let mut totals = TOTALS.lock().unwrap();
        let e = totals.entry(prev).or_insert((0, 0));
        e.0 += 1;
        e.1 += (now - t0).as_nanos() as u64;
        let due = DUMPED.with(|d| match d.get() {
            Some(t) if (now - t).as_millis() < 50 => false,
            _ => {
                d.set(Some(now));
                true
            }
        });
        // Another copy of this crate in the process may be recording to the same file.
        let fewer_than_the_file =
            || std::fs::read_to_string(&path).is_ok_and(|held| held.lines().count() > totals.len());
        if due && !fewer_than_the_file() {
            let mut text = String::new();
            for (n, (calls, ns)) in totals.iter() {
                text.push_str(&format!("{n} {calls} {ns}\n"));
            }
            let _ = std::fs::write(path, text);
        }
    }
}

#[cold]
fn note_slow(name: &'static str) {
    let path = std::env::var_os("DK_KERNEL_TRACE").filter(|p| !p.is_empty());
    if path.is_none() && !RECORD_WITHOUT_FILE.load(Ordering::Relaxed) {
        STATE.store(OFF, Ordering::Relaxed);
        return;
    }
    STATE.store(ON, Ordering::Relaxed);
    let mut called = CALLED.lock().unwrap();
    if called.insert(name) {
        if let Some(path) = path {
            let mut text = String::new();
            for n in called.iter() {
                text.push_str(n);
                text.push('\n');
            }
            let _ = std::fs::write(path, text);
        }
    }
}

/// The kernel entries called since recording began, sorted. Empty unless `DK_KERNEL_TRACE`
/// is set or `record()` was called.
pub fn called_entries() -> Vec<&'static str> {
    CALLED.lock().unwrap().iter().copied().collect()
}
