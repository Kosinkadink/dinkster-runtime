//! Records which kernel entries a run calls.
//!
//! With `DK_KERNEL_TRACE=<path>` set, every dispatch wrapper in this crate notes its entry
//! name, and the file at `<path>` always holds the sorted names called so far, one per line.
//! A backend that implements part of `KernelVtable` is written against this list: the
//! entries a model reaches on a backend that has them all.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

const UNKNOWN: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
static CALLED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// Notes a call of the kernel entry `name`. One relaxed load when recording is off.
#[inline(always)]
pub(crate) fn note(name: &'static str) {
    if STATE.load(Ordering::Relaxed) != OFF {
        note_slow(name);
    }
}

#[cold]
fn note_slow(name: &'static str) {
    let Some(path) = std::env::var_os("DK_KERNEL_TRACE").filter(|p| !p.is_empty()) else {
        STATE.store(OFF, Ordering::Relaxed);
        return;
    };
    STATE.store(ON, Ordering::Relaxed);
    let mut called = CALLED.lock().unwrap();
    if called.insert(name) {
        let mut text = String::new();
        for n in called.iter() {
            text.push_str(n);
            text.push('\n');
        }
        let _ = std::fs::write(path, text);
    }
}

/// The kernel entries called since the process started, sorted. Empty unless
/// `DK_KERNEL_TRACE` is set.
pub fn called_entries() -> Vec<&'static str> {
    CALLED.lock().unwrap().iter().copied().collect()
}
