//! Diagnostic only: where the host's time in a model call goes, recorded without waiting
//! for the device.
//!
//! With `DK_SPAN_TRACE=<path>` set, the process appends JSON lines to
//! `<path>.<pid>.jsonl`; `DK_SPAN_TRACE=1` writes them to standard error. Unset, empty or
//! `0`, nothing is recorded and every hook is one relaxed load.
//!
//! A line is a scope that has ended: an exported call (`call`), one forward of a model
//! over its blocks (`forward`), what precedes the model's own work in a forward
//! (`enter`), a pass over a weight arena's blocks (`pass`), a change of what an arena
//! holds on the device (`placement`), or a weight load (`load`). It carries
//! when the scope began (`t`, seconds since the Unix epoch), how long it took (`dur`,
//! seconds), the thread it ended on, and what each meter gained in the whole process while
//! it was open. Scopes nest, and a scope's gains include those of the scopes inside it and
//! of other threads.
//!
//! A `forward` begins before the model's weights are placed and before it waits for its
//! turn on the device, and ends when the model gives the pass up: for a pass that had the
//! device to itself, after it has waited for the device to finish, and otherwise when
//! its last work is queued. Its `enter` begins with it and ends when the model may start
//! its own work: placements, the wait for another model's pass, and waits for the device
//! that placing takes are inside it, so the forward less its `enter` is the model's work.
//! Where the model hands the blocks a closure for each, `enter` also covers the start of
//! the `pass`. A model whose blocks are all on the device and that shares it with other
//! work has a `forward` and no `pass`, since nothing is streamed. `route` says which:
//! 0 with the device to itself, 1 sharing the device, 2 computing in host memory,
//! 3 on the stream of the weights' own backend, where the model entered no lane.
//!
//! A meter counts calls, bytes, the seconds its calls took added up (`s`), and the seconds
//! during which at least one of them was running (`wall_s`):
//!
//! - `read`: weight file bytes read for a pack, past the file cache or through it.
//! - `host_copy`: bytes a pack copied from memory instead: host copies, or file pages
//!   the reader did not deliver.
//! - `pack`: pack functions, including the reads and copies they make.
//! - `h2d`, `d2h`: copy calls to and from the device. The time is the host's in the
//!   call: the whole copy when the call waits for it, queueing alone when it does not.
//! - `wait_compute`, `wait_dma`, `wait_event`: the host waiting for a device stream or
//!   event where the untraced runtime already waits. None is added.
//! - `stream_wait`: waits of one device stream for another's event that were queued.
//!   The device does the waiting, so only their number is known.
//! - `pack_buffer`: host buffers made for packs to write blocks into, with their bytes
//!   and no time. Such a buffer is given up when the work that read through it ends, or
//!   becomes a block's host copy, which a pass counts in `kept_bytes`.
//!
//! Three more meters tell setting a model's work up from running it: `graph_capture` is
//! the time from the start of a device graph's capture to its end, in which the work is
//! recorded and not run; `graph_launch` is the calls that run a captured graph, with the
//! host's time in them; `prewarm` is the calls that prepare a matrix product's plan.
//! The first pass over an arena captures and later ones launch, so the two show apart
//! in the lines of the passes.
//!
//! Every line also has `host_pool_bytes` and `host_required_bytes`, what the host memory
//! pool counted as held and as required by running work when the scope ended. A pass has in addition what the host held of its arena's blocks then:
//! `packed_copies_bytes`, copies of packed blocks that their checkpoint packs again;
//! `produced_bytes`, bytes kept of what packs produced, which the checkpoint also
//! rebuilds; and `unbacked_copies_bytes`, copies nothing else holds. Of the
//! first two it says what the blocks gained (`kept_bytes`) and lost (`dropped_bytes`)
//! during the pass, block by block and net, and the same between the arena's last pass
//! and this one (`kept_before_bytes`, `dropped_before_bytes`), which is where a load's
//! copies and what another model's pressure took show.
//!
//! `files` holds, for each weight file by name, the bytes read past the file cache
//! (`direct`), through it (`buffered`), and left to a copy out of the mapping (`mapped`).
//! Where the system says which pages its file cache holds (Linux), `direct` bytes were
//! not in it and `buffered` bytes were, except those of a block that stays in its
//! checkpoint, which are read through the cache whether it held them or not; elsewhere
//! every read is `buffered`.
//!
//! No scope waits for the device, so a pass ends when its last work is queued, not when
//! the device has done it. The device's time shows where the host next waits for it,
//! which for a forward is the copy of its result to the host (`d2h`).
//!
//! With `DK_SPAN_TRACE_DEVICE=1` as well, two more meters time what the device's streams
//! do while the host goes on: `device_waits_for_copies` is the compute stream waiting for
//! weights still being copied to the device, the part of a copy that computing did not
//! hide, and `device_copies_wait` is the copy stream waiting for computing to finish with
//! memory it reuses. Each such wait gets an event queued before and after it, and a
//! thread for each stream waits for those events in turn and reads the clock. That
//! thread may keep a processor busy, which the host-only trace does not. A wait is
//! added to the scopes open when the stream gets past it, which for copies queued
//! ahead can be after the call that queued them returned.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const UNKNOWN: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
static TRACE: OnceLock<Option<Trace>> = OnceLock::new();

/// What a meter measures. See the module.
#[derive(Clone, Copy)]
pub enum Meter {
    Read,
    HostCopy,
    Pack,
    H2d,
    D2h,
    WaitCompute,
    WaitDma,
    WaitEvent,
    StreamWait,
    DeviceWaitsForCopies,
    DeviceCopiesWait,
    GraphCapture,
    GraphLaunch,
    Prewarm,
    PackBuffer,
}

const METERS: usize = 15;
const NAMES: [&str; METERS] = [
    "read",
    "host_copy",
    "pack",
    "h2d",
    "d2h",
    "wait_compute",
    "wait_dma",
    "wait_event",
    "stream_wait",
    "device_waits_for_copies",
    "device_copies_wait",
    "graph_capture",
    "graph_launch",
    "prewarm",
    "pack_buffer",
];

/// How bytes of a weight file reached a pack.
#[derive(Clone, Copy)]
pub enum FileBytes {
    Direct,
    Buffered,
    Mapped,
}

#[derive(Default)]
struct Running {
    calls: u32,
    since: Option<Instant>,
    wall_ns: u64,
}

#[derive(Default)]
struct MeterState {
    calls: AtomicU64,
    bytes: AtomicU64,
    ns: AtomicU64,
    running: Mutex<Running>,
}

struct Trace {
    sink: Mutex<Box<dyn Write + Send>>,
    began: Instant,
    began_unix_s: f64,
    meters: [MeterState; METERS],
    files: Mutex<BTreeMap<String, [u64; 3]>>,
}

/// Calls, bytes, summed nanoseconds and wall nanoseconds of each meter, and the bytes of
/// each file, at one moment.
struct Totals {
    meters: [[u64; 4]; METERS],
    files: BTreeMap<String, [u64; 3]>,
}

impl Trace {
    fn open() -> Option<Self> {
        let to = std::env::var_os("DK_SPAN_TRACE").filter(|v| !v.is_empty() && v.as_os_str() != std::ffi::OsStr::new("0"))?;
        let sink: Box<dyn Write + Send> = if to == "1" {
            Box::new(std::io::stderr())
        } else {
            let mut path = to;
            path.push(format!(".{}.jsonl", std::process::id()));
            match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                Ok(file) => Box::new(file),
                Err(e) => {
                    eprintln!("DK_SPAN_TRACE: {}: {e}; nothing is traced", Path::new(&path).display());
                    return None;
                }
            }
        };
        let began_unix_s = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs_f64();
        let trace = Self {
            sink: Mutex::new(sink),
            began: Instant::now(),
            began_unix_s,
            meters: Default::default(),
            files: Mutex::default(),
        };
        trace.write(format!(
            "{{\"kind\":\"trace\",\"version\":1,\"t\":{began_unix_s:.6},\"pid\":{},\"os\":\"{}\"}}\n",
            std::process::id(),
            std::env::consts::OS
        ));
        Some(trace)
    }

    fn write(&self, line: String) {
        let mut sink = self.sink.lock().unwrap();
        let _ = sink.write_all(line.as_bytes());
        let _ = sink.flush();
    }

    fn unix_s(&self, at: Instant) -> f64 {
        self.began_unix_s + at.duration_since(self.began).as_secs_f64()
    }

    fn totals(&self, now: Instant) -> Totals {
        let mut meters = [[0u64; 4]; METERS];
        for (m, state) in meters.iter_mut().zip(&self.meters) {
            let running = state.running.lock().unwrap();
            let open = running.since.map_or(0, |since| now.duration_since(since).as_nanos() as u64);
            *m = [
                state.calls.load(Relaxed),
                state.bytes.load(Relaxed),
                state.ns.load(Relaxed),
                running.wall_ns + open,
            ];
        }
        Totals { meters, files: self.files.lock().unwrap().clone() }
    }
}

fn trace() -> Option<&'static Trace> {
    TRACE.get().and_then(Option::as_ref)
}

/// Whether the trace is recorded. One relaxed load once the environment has been read.
#[inline(always)]
pub fn on() -> bool {
    match STATE.load(Relaxed) {
        ON => true,
        OFF => false,
        _ => start(),
    }
}

#[cold]
fn start() -> bool {
    let on = TRACE.get_or_init(Trace::open).is_some();
    STATE.store(if on { ON } else { OFF }, Relaxed);
    on
}

/// One call a meter times, from `begin` until it is dropped.
pub struct Timed {
    meter: Meter,
    began: Option<Instant>,
    bytes: u64,
}

/// Starts timing a call of `meter`. Nothing when the trace is off.
#[inline(always)]
pub fn begin(meter: Meter) -> Timed {
    let began = if on() { begin_on(meter) } else { None };
    Timed { meter, began, bytes: 0 }
}

#[cold]
fn begin_on(meter: Meter) -> Option<Instant> {
    let now = Instant::now();
    let mut running = trace()?.meters[meter as usize].running.lock().unwrap();
    if running.calls == 0 {
        running.since = Some(now);
    }
    running.calls += 1;
    Some(now)
}

impl Timed {
    /// Adds bytes the call moved.
    #[inline(always)]
    pub fn bytes(&mut self, bytes: usize) {
        self.bytes += bytes as u64;
    }
}

impl Drop for Timed {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(began) = self.began {
            end_on(self.meter, began, self.bytes);
        }
    }
}

#[cold]
fn end_on(meter: Meter, began: Instant, bytes: u64) {
    let Some(trace) = trace() else { return };
    let state = &trace.meters[meter as usize];
    let now = Instant::now();
    state.calls.fetch_add(1, Relaxed);
    state.bytes.fetch_add(bytes, Relaxed);
    state.ns.fetch_add(now.duration_since(began).as_nanos() as u64, Relaxed);
    let mut running = state.running.lock().unwrap();
    running.calls -= 1;
    if running.calls == 0 {
        if let Some(since) = running.since.take() {
            running.wall_ns += now.duration_since(since).as_nanos() as u64;
        }
    }
}

/// Counts a call of `meter` that is not timed.
#[inline(always)]
pub fn count(meter: Meter) {
    if on() {
        if let Some(trace) = trace() {
            trace.meters[meter as usize].calls.fetch_add(1, Relaxed);
        }
    }
}

/// Counts a call of `meter` that is not timed, and the bytes it made or moved.
#[inline(always)]
pub fn count_bytes(meter: Meter, bytes: usize) {
    if on() {
        if let Some(trace) = trace() {
            let state = &trace.meters[meter as usize];
            state.calls.fetch_add(1, Relaxed);
            state.bytes.fetch_add(bytes as u64, Relaxed);
        }
    }
}

/// Adds bytes of the weight file at `path` that reached a pack as `how`.
#[inline(always)]
pub fn file_bytes(path: &Path, how: FileBytes, bytes: u64) {
    if bytes > 0 && on() {
        file_bytes_on(path, how, bytes);
    }
}

#[cold]
fn file_bytes_on(path: &Path, how: FileBytes, bytes: u64) {
    let Some(trace) = trace() else { return };
    let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
    let mut files = trace.files.lock().unwrap();
    match files.get_mut(name.as_ref()) {
        Some(file) => file[how as usize] += bytes,
        None => {
            let mut file = [0u64; 3];
            file[how as usize] = bytes;
            files.insert(name.into_owned(), file);
        }
    }
}

struct Open {
    kind: &'static str,
    name: String,
    began: Instant,
    at: Totals,
    fields: Vec<(&'static str, u64)>,
}

/// A stretch of work that is written as one line when it is dropped. Nothing when the
/// trace is off.
#[derive(Default)]
pub struct Scope(Option<Box<Open>>);

/// Starts a scope of `kind` named by `name`, which is called only when the trace is on.
#[inline(always)]
pub fn scope(kind: &'static str, name: impl FnOnce() -> String) -> Scope {
    if on() {
        scope_on(kind, name())
    } else {
        Scope(None)
    }
}

/// The scope of the exported call `name`.
#[inline(always)]
pub fn call(name: &'static str) -> Scope {
    scope("call", || name.to_string())
}

#[cold]
fn scope_on(kind: &'static str, name: String) -> Scope {
    let Some(trace) = trace() else { return Scope(None) };
    let began = Instant::now();
    Scope(Some(Box::new(Open { kind, name, began, at: trace.totals(began), fields: Vec::new() })))
}

impl Scope {
    /// Whether the scope is recorded.
    #[inline(always)]
    pub fn is_open(&self) -> bool {
        self.0.is_some()
    }

    /// Names the scope, for one that began before what names it could be asked.
    pub fn name(&mut self, name: impl FnOnce() -> String) {
        if let Some(open) = &mut self.0 {
            open.name = name();
        }
    }

    /// Adds a number to the scope's line.
    pub fn set(&mut self, key: &'static str, value: u64) {
        if let Some(open) = &mut self.0 {
            open.fields.push((key, value));
        }
    }
}

static THREADS: AtomicU32 = AtomicU32::new(0);
thread_local! {
    static THREAD: u32 = THREADS.fetch_add(1, Relaxed);
}

fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Drop for Scope {
    fn drop(&mut self) {
        let (Some(open), Some(trace)) = (self.0.take(), trace()) else { return };
        let now = Instant::now();
        let end = trace.totals(now);
        let mut line = format!(
            "{{\"kind\":\"{}\",\"name\":{},\"t\":{:.6},\"dur\":{:.6},\"thread\":{}",
            open.kind,
            quoted(&open.name),
            trace.unix_s(open.began),
            now.duration_since(open.began).as_secs_f64(),
            THREAD.with(|t| *t)
        );
        for (key, value) in &open.fields {
            line.push_str(&format!(",\"{key}\":{value}"));
        }
        let pool = crate::HostRamPool::global();
        line.push_str(&format!(
            ",\"host_pool_bytes\":{},\"host_required_bytes\":{}",
            pool.held_bytes(),
            pool.required_bytes()
        ));
        for (i, name) in NAMES.iter().enumerate() {
            let [calls, bytes, ns, wall_ns] =
                std::array::from_fn(|k| end.meters[i][k] - open.at.meters[i][k]);
            if calls == 0 && wall_ns == 0 {
                continue;
            }
            line.push_str(&format!(
                ",\"{name}\":{{\"calls\":{calls},\"bytes\":{bytes},\"s\":{:.6},\"wall_s\":{:.6}}}",
                ns as f64 / 1e9,
                wall_ns as f64 / 1e9
            ));
        }
        let mut files = String::new();
        for (name, bytes) in &end.files {
            let before = open.at.files.get(name).copied().unwrap_or_default();
            let [direct, buffered, mapped] = std::array::from_fn(|k| bytes[k] - before[k]);
            if direct + buffered + mapped == 0 {
                continue;
            }
            files.push_str(&format!(
                "{}{}:{{\"direct\":{direct},\"buffered\":{buffered},\"mapped\":{mapped}}}",
                if files.is_empty() { "" } else { "," },
                quoted(name)
            ));
        }
        if !files.is_empty() {
            line.push_str(&format!(",\"files\":{{{files}}}"));
        }
        line.push_str("}\n");
        trace.write(line);
    }
}

/// Whether the device's stream waits are timed too (`DK_SPAN_TRACE_DEVICE=1`).
pub fn device_on() -> bool {
    static DEVICE: OnceLock<bool> = OnceLock::new();
    on() && *DEVICE.get_or_init(|| std::env::var("DK_SPAN_TRACE_DEVICE").as_deref() == Ok("1"))
}

/// A wait on a device stream: the events queued on the stream before and after it.
struct DeviceWait {
    meter: Meter,
    before: crate::GpuEvent,
    after: crate::GpuEvent,
}

static WATCHERS: Mutex<BTreeMap<usize, std::sync::mpsc::Sender<DeviceWait>>> = Mutex::new(BTreeMap::new());
static WATCHED: AtomicU64 = AtomicU64::new(0);

/// Waits for an event without the wait counting as the host's.
fn reached(event: &crate::GpuEvent) -> Instant {
    event.bind_ctx();
    unsafe { (event.hal.event_sync)(event.ev) };
    Instant::now()
}

/// Times a wait queued on `stream`, between the events `before` and `after` that were
/// recorded on it around the wait, and adds it to `meter`. The stream's thread waits
/// for them; the caller does not.
pub fn device_wait(stream: usize, meter: Meter, before: crate::GpuEvent, after: crate::GpuEvent) {
    let Some(trace) = trace() else { return };
    let mut watchers = WATCHERS.lock().unwrap();
    let watcher = watchers.entry(stream).or_insert_with(|| {
        let (queue, waits) = std::sync::mpsc::channel::<DeviceWait>();
        std::thread::spawn(move || {
            for wait in waits {
                let began = reached(&wait.before);
                let ns = reached(&wait.after).duration_since(began).as_nanos() as u64;
                let state = &trace.meters[wait.meter as usize];
                state.calls.fetch_add(1, Relaxed);
                state.ns.fetch_add(ns, Relaxed);
                state.running.lock().unwrap().wall_ns += ns;
                drop(wait);
                WATCHED.fetch_sub(1, Relaxed);
            }
        });
        queue
    });
    WATCHED.fetch_add(1, Relaxed);
    if watcher.send(DeviceWait { meter, before, after }).is_err() {
        WATCHED.fetch_sub(1, Relaxed);
    }
}

/// Returns once every wait handed to `device_wait` has been timed and its events are
/// gone, which a device's context must outlive. The streams have to have been waited for.
pub fn settle_device_waits() {
    if STATE.load(Relaxed) != ON {
        return;
    }
    let began = Instant::now();
    while WATCHED.load(Relaxed) > 0 && began.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

thread_local! {
    static CAPTURE: std::cell::RefCell<Option<Timed>> = const { std::cell::RefCell::new(None) };
}

/// Says that this thread began capturing a device graph.
#[inline(always)]
pub fn graph_capture_began() {
    if on() {
        CAPTURE.with(|capture| *capture.borrow_mut() = Some(begin(Meter::GraphCapture)));
    }
}

/// Says that this thread's capture of a device graph ended.
#[inline(always)]
pub fn graph_capture_ended() {
    if on() {
        CAPTURE.with(|capture| capture.borrow_mut().take());
    }
}
