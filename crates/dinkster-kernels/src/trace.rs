//! Records which kernel entries a run calls.
//!
//! With `DK_KERNEL_TRACE=<path>` set, every dispatch wrapper in this crate notes its entry
//! name, and the file at `<path>` always holds the sorted names called so far, one per line.
//! `record()` turns the same recording on from code, without a file.
//! A backend that implements part of `KernelVtable` is written against this list: the
//! entries a model reaches on a backend that has them all.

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
