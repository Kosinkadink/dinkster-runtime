//! In-order command streams with CUDA stream semantics on top of Vulkan queues.
//!
//! Each stream owns a command pool and a timeline semaphore. Work is recorded into an open
//! command buffer and submitted in batches; every submission waits for the stream's previous
//! timeline value, so batches complete in order even when two streams share one `VkQueue`.
//! Consecutive commands inside a batch are separated by a full memory barrier, matching the
//! ordering a CUDA stream gives to kernels and copies.
//!
//! Eager batches hold at most `FLUSH_COMMANDS` commands, and a captured graph is recorded into
//! command buffers of at most `GRAPH_SUBMIT_COMMANDS` commands, replayed as one submission each
//! in timeline order. Both bounds keep every submission far below a driver's job timeout
//! (2 s under Windows WDDM, 5 s for xe compute): about 0.5 s at most on an Arc B570. `DINKSTER_VULKAN_GRAPH_SUBMIT_COMMANDS` overrides the bound (0 keeps a
//! graph in one command buffer), and `DINKSTER_VULKAN_SUBMIT_TIMING=1` waits for every
//! submission and prints each new longest one, for measuring the bound on a device.

use super::context::{DeviceShared, Staging};
use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::Instant;

/// Bytes moved through one staging buffer per copy command.
pub(crate) const STAGING_CHUNK: usize = 32 << 20;
/// An open batch is submitted once it holds this many commands or staged bytes, so a stream
/// that is never synchronized still makes forward progress with bounded staging memory, and
/// no submission nears a driver's job timeout (the bound captured graphs use too).
const FLUSH_COMMANDS: usize = GRAPH_SUBMIT_COMMANDS;
const FLUSH_STAGED_BYTES: usize = 128 << 20;
/// Commands per command buffer of a captured graph (see the module documentation).
const GRAPH_SUBMIT_COMMANDS: usize = 32;
/// Staging memory held by submitted but unfinished batches before the host waits for the
/// oldest one, which keeps a producer that outruns the GPU at a bounded footprint.
const MAX_INFLIGHT_STAGED_BYTES: usize = 512 << 20;

/// A `VkQueue` with the external synchronization Vulkan requires for `vkQueueSubmit`.
pub(crate) struct QueueSlot {
    pub family: u32,
    pub queue: Mutex<vk::Queue>,
}

struct HostCopy {
    src: *const u8,
    dst: *mut u8,
    len: usize,
}

#[derive(Default)]
struct Batch {
    cmd: vk::CommandBuffer,
    /// Command buffers of a capture ended before `cmd`, with their command counts.
    done: Vec<(vk::CommandBuffer, usize)>,
    value: u64,
    commands: usize,
    staged_bytes: usize,
    staging: Vec<Staging>,
    host_copies: Vec<HostCopy>,
    /// Points on other streams this batch waits for. When the batch retires, those points
    /// have completed too, so their deferred host copies run first, before its own.
    deps: Vec<(Arc<Stream>, u64)>,
}

struct State {
    last_submitted: u64,
    inflight_staged: usize,
    open: Option<Batch>,
    inflight: VecDeque<Batch>,
    spare: Vec<vk::CommandBuffer>,
    capture: Option<Batch>,
    capture_error: Option<String>,
}

// SAFETY: raw host pointers in `HostCopy` are caller-owned destinations whose lifetime the
// caller guarantees until the stream is synchronized, exactly as with `cudaMemcpyAsync`.
unsafe impl Send for State {}

pub struct Stream {
    pub(crate) shared: Arc<DeviceShared>,
    pub(crate) queue: Arc<QueueSlot>,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    state: Mutex<State>,
}

/// A device address resolved to the buffer that contains it.
#[derive(Clone, Copy, Debug)]
pub struct BufRef {
    pub buffer: vk::Buffer,
    pub offset: u64,
}

impl Stream {
    pub(crate) fn new(shared: Arc<DeviceShared>, queue: Arc<QueueSlot>) -> Result<Arc<Self>> {
        let d = &shared.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }?;
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = match unsafe {
            d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
        } {
            Ok(s) => s,
            Err(e) => {
                unsafe { d.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        Ok(Arc::new(Self {
            shared,
            queue,
            pool,
            timeline,
            state: Mutex::new(State {
                last_submitted: 0,
                inflight_staged: 0,
                open: None,
                inflight: VecDeque::new(),
                spare: Vec::new(),
                capture: None,
                capture_error: None,
            }),
        }))
    }

    /// Opaque handle passed through the `*mut c_void` stream parameters of the HAL API.
    #[inline]
    pub fn as_raw(self: &Arc<Self>) -> *mut c_void {
        Arc::as_ptr(self) as *mut c_void
    }

    /// Reborrows a stream from its raw handle.
    ///
    /// # Safety
    /// `raw` must come from [`Stream::as_raw`] on a stream that is still alive.
    #[inline]
    pub unsafe fn from_raw<'a>(raw: *mut c_void) -> &'a Stream {
        &*(raw as *const Stream)
    }

    /// Clones an [`Arc<Stream>`] from a live raw handle produced by [`Stream::as_raw`].
    ///
    /// # Safety
    /// `raw` must be null or come from [`Stream::as_raw`] on a stream that is still alive.
    #[inline]
    pub unsafe fn arc_from_raw(raw: *mut c_void) -> Option<Arc<Self>> {
        if raw.is_null() {
            return None;
        }
        let ptr = raw as *const Self;
        Arc::increment_strong_count(ptr);
        Some(Arc::from_raw(ptr))
    }

    pub(crate) fn shared(&self) -> &DeviceShared {
        &self.shared
    }

    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    pub fn device(&self) -> &ash::Device {
        &self.shared.device
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn alloc_cmd(&self, st: &mut State, reusable: bool) -> Result<vk::CommandBuffer> {
        let d = &self.shared.device;
        let cmd = match st.spare.pop() {
            Some(c) => c,
            None => unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }?[0],
        };
        let flags = if reusable {
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(flags))
        }?;
        Ok(cmd)
    }

    fn full_barrier(
        &self,
        cmd: vk::CommandBuffer,
        dst_stage: vk::PipelineStageFlags,
        dst: vk::AccessFlags,
    ) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(dst);
        unsafe {
            self.shared.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            )
        };
    }

    /// Records one command into the open batch (or the active capture) after a full barrier
    /// against everything recorded before it on this stream.
    fn record_locked(
        &self,
        st: &mut State,
        staging: Vec<Staging>,
        host_copies: Vec<HostCopy>,
        f: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let capturing = st.capture.is_some();
        let limit = graph_submit_commands();
        if limit > 0 && st.capture.as_ref().is_some_and(|b| b.commands >= limit) {
            // The next command starts a new command buffer, without a barrier: replay orders
            // the buffers on the timeline semaphore.
            let next = self.alloc_cmd(st, true)?;
            let batch = st.capture.as_mut().expect("capture exists");
            let d = &self.shared.device;
            if let Err(e) = unsafe { d.end_command_buffer(batch.cmd) } {
                unsafe { d.free_command_buffers(self.pool, &[next]) };
                return Err(anyhow!("vkEndCommandBuffer failed: {e}"));
            }
            let ended = std::mem::replace(&mut batch.cmd, next);
            batch.done.push((ended, batch.commands));
            batch.commands = 0;
        }
        if !capturing && st.open.is_none() {
            let cmd = self.alloc_cmd(st, false)?;
            st.open = Some(Batch {
                cmd,
                ..Default::default()
            });
        }
        let batch = if capturing {
            st.capture.as_mut()
        } else {
            st.open.as_mut()
        }
        .expect("batch exists");
        if batch.commands > 0 {
            self.full_barrier(
                batch.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
        }
        f(&self.shared.device, batch.cmd);
        batch.commands += 1;
        batch.staged_bytes += staging.iter().map(|s| s.size).sum::<usize>();
        batch.staging.extend(staging);
        batch.host_copies.extend(host_copies);
        let full = batch.commands >= FLUSH_COMMANDS || batch.staged_bytes >= FLUSH_STAGED_BYTES;
        if !capturing && full {
            self.flush_locked(st)?;
            self.reap_locked(st)?;
            while st.inflight_staged > MAX_INFLIGHT_STAGED_BYTES {
                let oldest = st.inflight.front().map(|b| b.value).unwrap_or(0);
                self.wait_value(oldest)?;
                let before = st.inflight.len();
                self.reap_locked(st)?;
                if st.inflight.len() == before {
                    // The oldest batch waits on another stream, or another thread is retiring;
                    // the next synchronization releases its staging.
                    break;
                }
            }
        }
        Ok(())
    }

    /// Records a caller-provided command (for example a compute dispatch) in stream order.
    pub fn record(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let mut st = self.lock();
        self.record_locked(&mut st, Vec::new(), Vec::new(), f)
    }

    /// Submits `cmd`, which holds `commands` commands, to signal `value` once `prev` on this
    /// stream and every `extra` point completed.
    fn submit(
        &self,
        cmd: vk::CommandBuffer,
        commands: usize,
        value: u64,
        prev: u64,
        extra: &[(Arc<Stream>, u64)],
    ) -> Result<()> {
        let mut sems = Vec::with_capacity(extra.len() + 1);
        let mut vals = Vec::with_capacity(extra.len() + 1);
        if prev > 0 {
            sems.push(self.timeline);
            vals.push(prev);
        }
        for (s, v) in extra {
            sems.push(s.timeline);
            vals.push(*v);
        }
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; sems.len()];
        let signal = [self.timeline];
        let signal_vals = [value];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&vals)
            .signal_semaphore_values(&signal_vals);
        let cmds = [cmd];
        let info = vk::SubmitInfo::default()
            .wait_semaphores(&sems)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cmds)
            .signal_semaphores(&signal)
            .push_next(&mut tl);
        let start = Instant::now();
        {
            let q = self.queue.queue.lock().unwrap_or_else(|p| p.into_inner());
            unsafe {
                self.shared
                    .device
                    .queue_submit(*q, &[info], vk::Fence::null())
            }
            .map_err(|e| anyhow!("vkQueueSubmit failed: {e}"))?;
        }
        if submit_timing() {
            self.wait_value(value)?;
            report_submission(start.elapsed().as_micros() as u64, commands);
        }
        Ok(())
    }

    fn flush_locked(&self, st: &mut State) -> Result<()> {
        let Some(mut batch) = st.open.take() else {
            return Ok(());
        };
        if batch.commands > 0 {
            // Make device writes available to the host before the timeline signal, so host
            // reads of pinned or staging memory after a wait observe them.
            self.full_barrier(
                batch.cmd,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        }
        let d = &self.shared.device;
        unsafe { d.end_command_buffer(batch.cmd) }?;
        let value = st.last_submitted + 1;
        self.submit(batch.cmd, batch.commands, value, st.last_submitted, &batch.deps)?;
        st.last_submitted = value;
        batch.value = value;
        st.inflight_staged += batch.staged_bytes;
        st.inflight.push_back(batch);
        Ok(())
    }

    /// Retires completed batches that wait on no other stream, without blocking. A batch
    /// with cross-stream dependencies retires through [`Stream::retire_upto`] instead, which
    /// runs the dependencies' host copies first.
    fn reap_locked(&self, st: &mut State) -> Result<()> {
        if st.inflight.front().map_or(true, |b| !b.deps.is_empty()) {
            return Ok(());
        }
        let _retiring = match self.shared.retire.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(()),
        };
        let done = self.completed_value();
        while st
            .inflight
            .front()
            .is_some_and(|b| b.value <= done && b.deps.is_empty())
        {
            let b = st.inflight.pop_front().expect("front exists");
            // Batches reaped here wait on no other stream, so nothing is released.
            self.finish_locked(st, b, &mut Vec::new())?;
        }
        Ok(())
    }

    /// Runs a retired batch's host copies and recycles its resources. The streams it waited
    /// on move to `released`, even when recycling fails; the caller drops them once it holds
    /// no lock, because dropping the last reference to a stream retires that stream's work.
    fn finish_locked(
        &self,
        st: &mut State,
        b: Batch,
        released: &mut Vec<Arc<Stream>>,
    ) -> Result<()> {
        released.extend(b.deps.into_iter().map(|(s, _)| s));
        st.inflight_staged -= b.staged_bytes;
        for hc in &b.host_copies {
            unsafe { std::ptr::copy_nonoverlapping(hc.src, hc.dst, hc.len) };
        }
        self.shared.release_staging(b.staging);
        // Graph launches are tracked without a command buffer of their own.
        if b.cmd != vk::CommandBuffer::null() {
            unsafe {
                self.shared
                    .device
                    .reset_command_buffer(b.cmd, vk::CommandBufferResetFlags::empty())
            }?;
            st.spare.push(b.cmd);
        }
        Ok(())
    }

    /// Retires every completed batch up to `upto`, without waiting for the GPU. The points a
    /// batch waited on retire before its own host copies run, so an earlier readback that an
    /// event orders before a later one never overwrites the later one's host memory.
    fn retire_upto(&self, upto: u64) -> Result<()> {
        let mut released = Vec::new();
        let result = {
            let _retiring = self.shared.retire.lock().unwrap_or_else(|p| p.into_inner());
            self.retire_upto_held(upto, &mut released)
        };
        drop(released);
        result
    }

    /// Body of [`Stream::retire_upto`]; the caller holds the device's retire lock, so no other
    /// thread removes this stream's oldest batch while its dependencies retire.
    fn retire_upto_held(&self, upto: u64, released: &mut Vec<Arc<Stream>>) -> Result<()> {
        loop {
            let deps = {
                let st = self.lock();
                match st.inflight.front() {
                    Some(b) if b.value <= upto.min(self.completed_value()) => b.deps.clone(),
                    _ => return Ok(()),
                }
            };
            // `released` holds the streams before any step can fail, so an error never drops
            // the last reference to one under the retire lock.
            let start = released.len();
            let values: Vec<u64> = deps.iter().map(|&(_, v)| v).collect();
            released.extend(deps.into_iter().map(|(s, _)| s));
            for (i, v) in values.into_iter().enumerate() {
                let s = Arc::clone(&released[start + i]);
                s.retire_upto_held(v, released)?;
            }
            let mut st = self.lock();
            let b = st
                .inflight
                .pop_front()
                .expect("only the retire lock holder removes batches");
            self.finish_locked(&mut st, b, released)?;
        }
    }

    fn wait_value(&self, value: u64) -> Result<()> {
        if value == 0 {
            return Ok(());
        }
        let sems = [self.timeline];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.shared.device.wait_semaphores(&info, u64::MAX) }
            .map_err(|e| anyhow!("vkWaitSemaphores failed: {e}"))
    }

    /// Submits pending work and returns the timeline value that marks its completion.
    pub fn flush(&self) -> Result<u64> {
        let mut st = self.lock();
        self.flush_locked(&mut st)?;
        Ok(st.last_submitted)
    }

    /// Blocks until every command recorded so far has completed (`cudaStreamSynchronize`).
    pub fn synchronize(&self) -> Result<()> {
        let target = self.flush()?;
        let res = self.wait_and_retire(target);
        super::context::reap_for_shared(&self.shared);
        res
    }

    pub(crate) fn wait_and_retire(&self, target: u64) -> Result<()> {
        self.wait_value(target)?;
        self.retire_upto(target)
    }

    /// Value of the most recent submission (`0` before the first one).
    pub fn last_submitted(&self) -> u64 {
        self.lock().last_submitted
    }

    pub fn completed_value(&self) -> u64 {
        unsafe {
            self.shared
                .device
                .get_semaphore_counter_value(self.timeline)
        }
        .unwrap_or(0)
    }

    /// Makes later work on this stream wait for `value` on another stream's timeline.
    pub(crate) fn wait_on(&self, other: &Arc<Stream>, value: u64) -> Result<()> {
        if value == 0 || std::ptr::eq(other.as_ref(), self) {
            return Ok(());
        }
        if !Arc::ptr_eq(&other.shared, &self.shared) {
            // Timeline semaphores do not cross logical devices; wait on the host instead.
            return other.wait_and_retire(value);
        }
        let mut st = self.lock();
        let batch = if st.capture.is_some() {
            st.capture.as_mut().expect("capture exists")
        } else {
            if st.open.is_none() {
                let cmd = self.alloc_cmd(&mut st, false)?;
                st.open = Some(Batch {
                    cmd,
                    ..Default::default()
                });
            }
            st.open.as_mut().expect("open batch exists")
        };
        batch.deps.push((Arc::clone(other), value));
        Ok(())
    }

    fn capture_fail(&self, st: &mut State, what: &str) -> anyhow::Error {
        let msg = format!("{what} is not allowed while the stream is capturing a command graph");
        st.capture_error.get_or_insert_with(|| msg.clone());
        anyhow!(msg)
    }

    /// Copies `src` host bytes to device range `dst` in stream order. Pageable sources are
    /// copied into staging memory before this call returns, so the caller may reuse them.
    pub(crate) fn copy_h2d(&self, dst: BufRef, src: *const u8, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock();
        if let Some(slices) = self.shared.host_buffer_slices(src as usize, len) {
            let mut dst_off = dst.offset;
            for (h, sub_len) in slices {
                self.record_locked(&mut st, Vec::new(), Vec::new(), |d, cmd| unsafe {
                    d.cmd_copy_buffer(
                        cmd,
                        h.buffer,
                        dst.buffer,
                        &[region(h.offset, dst_off, sub_len)],
                    )
                })?;
                dst_off += sub_len as u64;
            }
            return Ok(());
        }
        if st.capture.is_some() {
            return Err(self.capture_fail(&mut st, "a pageable host-to-device copy"));
        }
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(STAGING_CHUNK);
            let stg = self.shared.acquire_staging(n)?;
            unsafe { std::ptr::copy_nonoverlapping(src.add(off), stg.ptr, n) };
            let sbuf = stg.buffer;
            self.record_locked(&mut st, vec![stg], Vec::new(), |d, cmd| unsafe {
                d.cmd_copy_buffer(
                    cmd,
                    sbuf,
                    dst.buffer,
                    &[region(0, dst.offset + off as u64, n)],
                )
            })?;
            off += n;
        }
        Ok(())
    }

    /// Copies device range `src` to `dst` host bytes in stream order. Pageable destinations are
    /// written when the stream (or an event recorded after this copy) is synchronized.
    pub(crate) fn copy_d2h(&self, dst: *mut u8, src: BufRef, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut st = self.lock();
        if let Some(slices) = self.shared.host_buffer_slices(dst as usize, len) {
            let mut src_off = src.offset;
            for (h, sub_len) in slices {
                self.record_locked(&mut st, Vec::new(), Vec::new(), |d, cmd| unsafe {
                    d.cmd_copy_buffer(
                        cmd,
                        src.buffer,
                        h.buffer,
                        &[region(src_off, h.offset, sub_len)],
                    )
                })?;
                src_off += sub_len as u64;
            }
            return Ok(());
        }
        if st.capture.is_some() {
            return Err(self.capture_fail(&mut st, "a pageable device-to-host copy"));
        }
        let mut off = 0usize;
        while off < len {
            let n = (len - off).min(STAGING_CHUNK);
            let stg = self.shared.acquire_staging(n)?;
            let (sbuf, sptr) = (stg.buffer, stg.ptr);
            let hc = HostCopy {
                src: sptr,
                dst: unsafe { dst.add(off) },
                len: n,
            };
            self.record_locked(&mut st, vec![stg], vec![hc], |d, cmd| unsafe {
                d.cmd_copy_buffer(
                    cmd,
                    src.buffer,
                    sbuf,
                    &[region(src.offset + off as u64, 0, n)],
                )
            })?;
            off += n;
        }
        Ok(())
    }

    pub(crate) fn copy_d2d(
        &self,
        dst: BufRef,
        src: BufRef,
        regions: &[(u64, u64, u64)],
    ) -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        let regs: Vec<vk::BufferCopy> = regions
            .iter()
            .map(|&(s, d, n)| vk::BufferCopy {
                src_offset: src.offset + s,
                dst_offset: dst.offset + d,
                size: n,
            })
            .collect();
        let mut st = self.lock();
        self.record_locked(&mut st, Vec::new(), Vec::new(), |d, cmd| unsafe {
            d.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &regs)
        })
    }

    /// Fills `len` bytes with `byte`. The 4-byte aligned middle uses `vkCmdFillBuffer`; the
    /// unaligned head and tail are copied from a small constant staging buffer, which also
    /// keeps the fill valid inside a captured graph.
    pub(crate) fn fill(&self, dst: BufRef, byte: u8, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let start = dst.offset;
        let end = start + len as u64;
        let mid_start = (start + 3) & !3;
        let mid_end = end & !3;
        let word = u32::from_ne_bytes([byte; 4]);
        let mut st = self.lock();
        let edges = if mid_end > mid_start {
            self.record_locked(&mut st, Vec::new(), Vec::new(), |d, cmd| unsafe {
                d.cmd_fill_buffer(cmd, dst.buffer, mid_start, mid_end - mid_start, word)
            })?;
            [(start, mid_start), (mid_end, end)]
        } else {
            [(start, end), (end, end)]
        };
        for (a, b) in edges.into_iter().filter(|(a, b)| b > a) {
            let n = (b - a) as usize;
            let stg = self.shared.acquire_staging(n)?;
            unsafe { std::ptr::write_bytes(stg.ptr, byte, n) };
            let sbuf = stg.buffer;
            self.record_locked(&mut st, vec![stg], Vec::new(), |d, cmd| unsafe {
                d.cmd_copy_buffer(cmd, sbuf, dst.buffer, &[region(0, a, n)])
            })?;
        }
        Ok(())
    }

    /// Starts recording a replayable command graph; work issued until [`Stream::end_capture`]
    /// is recorded instead of executed.
    pub fn begin_capture(&self) -> Result<()> {
        let mut st = self.lock();
        if st.capture.is_some() {
            bail!("stream is already capturing");
        }
        self.flush_locked(&mut st)?;
        let cmd = self.alloc_cmd(&mut st, true)?;
        st.capture = Some(Batch {
            cmd,
            ..Default::default()
        });
        st.capture_error = None;
        Ok(())
    }

    pub fn end_capture(self: &Arc<Self>) -> Result<Graph> {
        let mut st = self.lock();
        let Some(mut batch) = st.capture.take() else {
            bail!("stream is not capturing");
        };
        let d = &self.shared.device;
        let ended = unsafe { d.end_command_buffer(batch.cmd) };
        let failure = match (st.capture_error.take(), ended) {
            (Some(err), _) => Some(format!("graph capture failed: {err}")),
            (None, Err(e)) => Some(format!("vkEndCommandBuffer failed: {e}")),
            (None, Ok(())) => None,
        };
        batch.done.push((batch.cmd, batch.commands));
        if let Some(msg) = failure {
            let cmds: Vec<_> = batch.done.iter().map(|&(c, _)| c).collect();
            unsafe { d.free_command_buffers(self.pool, &cmds) };
            self.shared
                .release_staging(std::mem::take(&mut batch.staging));
            // Dropping the last reference to a stream the capture waited on retires that
            // stream, which must not happen under this stream's lock.
            drop(st);
            drop(batch);
            bail!(msg);
        }
        Ok(Graph {
            stream: Arc::clone(self),
            cmds: std::mem::take(&mut batch.done),
            staging: batch.staging,
            deps: batch.deps,
            last_launch: AtomicU64::new(0),
        })
    }

    /// Submits a captured graph after all earlier work on this stream.
    pub fn launch(&self, graph: &Graph) -> Result<()> {
        if !std::ptr::eq(graph.stream.as_ref(), self) {
            bail!("a graph replays only on the stream that captured it");
        }
        let mut st = self.lock();
        if st.capture.is_some() {
            return Err(self.capture_fail(&mut st, "launching a graph"));
        }
        self.flush_locked(&mut st)?;
        let mut value = st.last_submitted;
        for (i, &(cmd, commands)) in graph.cmds.iter().enumerate() {
            let deps: &[(Arc<Stream>, u64)] = if i == 0 { &graph.deps } else { &[] };
            self.submit(cmd, commands, value + 1, value, deps)?;
            value += 1;
            st.last_submitted = value;
        }
        st.inflight.push_back(Batch {
            value,
            deps: graph.deps.clone(),
            ..Default::default()
        });
        graph.last_launch.store(value, Ordering::Release);
        self.reap_locked(&mut st)
    }

    pub fn is_capturing(&self) -> bool {
        self.lock().capture.is_some()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let mut st = std::mem::replace(
            self.state.get_mut().unwrap_or_else(|p| p.into_inner()),
            State {
                last_submitted: 0,
                inflight_staged: 0,
                open: None,
                inflight: VecDeque::new(),
                spare: Vec::new(),
                capture: None,
                capture_error: None,
            },
        );
        let _ = self.flush_locked(&mut st);
        let _ = self.wait_value(st.last_submitted);
        let mut staging = Vec::new();
        for b in st.inflight.drain(..).chain(st.capture.take()) {
            for (s, v) in &b.deps {
                let _ = s.retire_upto(*v);
            }
            for hc in &b.host_copies {
                unsafe { std::ptr::copy_nonoverlapping(hc.src, hc.dst, hc.len) };
            }
            staging.extend(b.staging);
        }
        self.shared.release_staging(staging);
        unsafe {
            self.shared.device.destroy_command_pool(self.pool, None);
            self.shared.device.destroy_semaphore(self.timeline, None);
        }
    }
}

/// `GRAPH_SUBMIT_COMMANDS`, or `DINKSTER_VULKAN_GRAPH_SUBMIT_COMMANDS` when set.
fn graph_submit_commands() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("DINKSTER_VULKAN_GRAPH_SUBMIT_COMMANDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(GRAPH_SUBMIT_COMMANDS)
    })
}

/// `DINKSTER_VULKAN_SUBMIT_TIMING=1`: every submission is waited for and timed.
fn submit_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DINKSTER_VULKAN_SUBMIT_TIMING").as_deref() == Ok("1"))
}

/// Prints a submission's time, from `vkQueueSubmit` to its timeline signal, when it is the
/// longest in this process so far.
fn report_submission(micros: u64, commands: usize) {
    static LONGEST: AtomicU64 = AtomicU64::new(0);
    if LONGEST.fetch_max(micros, Ordering::Relaxed) < micros {
        eprintln!(
            "dinkster Vulkan: longest submission so far {:.1} ms ({commands} commands)",
            micros as f64 / 1000.0
        );
    }
}

fn region(src: u64, dst: u64, len: usize) -> vk::BufferCopy {
    vk::BufferCopy {
        src_offset: src,
        dst_offset: dst,
        size: len as u64,
    }
}

/// Captured, replayable command buffers (`cudaGraphExec_t`), submitted in order with their
/// command counts.
pub struct Graph {
    stream: Arc<Stream>,
    cmds: Vec<(vk::CommandBuffer, usize)>,
    staging: Vec<Staging>,
    deps: Vec<(Arc<Stream>, u64)>,
    last_launch: AtomicU64,
}

impl Drop for Graph {
    fn drop(&mut self) {
        let _ = self
            .stream
            .wait_and_retire(self.last_launch.load(Ordering::Acquire));
        let _st = self.stream.lock();
        let cmds: Vec<_> = self.cmds.iter().map(|&(c, _)| c).collect();
        unsafe {
            self.stream
                .shared
                .device
                .free_command_buffers(self.stream.pool, &cmds)
        };
        self.stream
            .shared
            .release_staging(std::mem::take(&mut self.staging));
    }
}

/// A point in one stream's timeline (`cudaEvent_t`).
#[derive(Default)]
pub struct Event {
    point: Mutex<Option<(Arc<Stream>, u64)>>,
}

impl Event {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the completion of all work recorded on `stream` so far.
    pub fn record(&self, stream: &Arc<Stream>) -> Result<()> {
        {
            let mut st = stream.lock();
            if st.capture.is_some() {
                return Err(stream.capture_fail(&mut st, "recording an event"));
            }
        }
        let value = stream.flush()?;
        *self.point.lock().unwrap_or_else(|p| p.into_inner()) = Some((Arc::clone(stream), value));
        Ok(())
    }

    fn point(&self) -> Option<(Arc<Stream>, u64)> {
        self.point.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Makes later work on `stream` wait for this event (`cudaStreamWaitEvent`).
    pub fn wait_on(&self, stream: &Stream) -> Result<()> {
        match self.point() {
            Some((src, value)) => stream.wait_on(&src, value),
            None => Ok(()),
        }
    }

    /// Blocks the host until the event completes (`cudaEventSynchronize`).
    pub fn synchronize(&self) -> Result<()> {
        match self.point() {
            Some((src, value)) => src.wait_and_retire(value),
            None => Ok(()),
        }
    }

    /// Non-blocking completion query (`cudaEventQuery`). Once it returns `true`, host
    /// destinations of pageable copies recorded before the event hold their data.
    pub fn is_complete(&self) -> bool {
        match self.point() {
            Some((src, value)) => src.completed_value() >= value && src.retire_upto(value).is_ok(),
            None => true,
        }
    }
}
