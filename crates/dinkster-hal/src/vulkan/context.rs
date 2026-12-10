//! One opened Vulkan device: queues and streams, budgeted buffer-device-address allocations,
//! staging and pinned-host import, and zero-spill memory telemetry.

use super::instance::{instance, Bfloat16Features, PhysicalDeviceInfo, BFLOAT16_EXTENSION};
use super::kernel::{Pipelines, ShaderCaps};
use super::stream::{BufRef, QueueSlot, Stream};
use super::wddm;
use crate::{CudaMemoryTelemetry, WddmDriverMode};
use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

/// Allocation granularity, matching the 2 MiB VMM granularity the CUDA path accounts with.
pub const GRANULARITY: usize = 2 << 20;
/// Size of each device's zeroed null page.
pub const NULL_PAGE_BYTES: usize = 64 << 10;
/// Staging buffers kept for reuse after their copies retire.
const STAGING_POOL_MAX_BYTES: usize = 256 << 20;
/// Alignment and size rounding of pinned host allocations, a multiple of every driver's
/// `minImportedHostPointerAlignment`.
pub const PINNED_ALIGN: usize = 64 << 10;
/// Maximum size of a single `VK_EXT_external_memory_host` `VkBuffer` slice so multi-gigabyte
/// `PinnedHostBuffer` allocations never exceed 32-bit `maxBufferSize` limits on RADV/ANV.
const HOST_IMPORT_SLICE_BYTES: usize = 1 << 30;

/// Error codes shared with `dk_vmm_alloc` in `cuda/hal.cu`.
pub mod code {
    pub const OVER_BUDGET: i32 = -100;
    pub const TOO_LARGE: i32 = -101;
    pub const OUT_OF_MEMORY: i32 = -102;
    pub const SPILL_GUARD: i32 = -105;
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Pinned host bytes allocated or registered by this process.
pub(crate) static PINNED_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Host bytes actually imported into a `VkDevice` via `VK_EXT_external_memory_host` (the only
/// host bytes that occupy WDDM `NonLocal` aperture).
pub(crate) static IMPORTED_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);

fn sub_imported_host_bytes(bytes: usize) {
    let mut cur = IMPORTED_HOST_BYTES.load(Ordering::Relaxed);
    while let Err(seen) = IMPORTED_HOST_BYTES.compare_exchange_weak(
        cur,
        cur.saturating_sub(bytes),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = seen;
    }
}

/// Host ranges allocated or registered as pinned, keyed by base address.
fn pinned_ranges() -> &'static Mutex<BTreeMap<usize, usize>> {
    static R: OnceLock<Mutex<BTreeMap<usize, usize>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn live_contexts() -> &'static Mutex<Vec<Weak<DeviceContext>>> {
    static L: OnceLock<Mutex<Vec<Weak<DeviceContext>>>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(Vec::new()))
}

/// Every open device context, oldest first.
pub fn contexts() -> Vec<Arc<DeviceContext>> {
    let mut l = lock(live_contexts());
    l.retain(|w| w.strong_count() > 0);
    l.iter().filter_map(Weak::upgrade).collect()
}

pub(crate) fn register_pinned_range(base: usize, len: usize) {
    lock(pinned_ranges()).insert(base, len);
}

pub(crate) fn take_pinned_range_len(base: usize) -> usize {
    lock(pinned_ranges()).get(&base).copied().unwrap_or(0)
}

/// Forgets a pinned range after every device has waited for and released any imported slices, as
/// `cudaFreeHost` and `cudaHostUnregister` synchronize before returning.
pub(crate) fn unregister_pinned_range(base: usize) {
    let range_len = lock(pinned_ranges()).remove(&base).unwrap_or(0);
    let end = base.saturating_add(range_len.max(1));
    for ctx in contexts() {
        {
            let mut failed = lock(&ctx.shared.import_failed);
            let keys: Vec<usize> = failed.range(base..end).copied().collect();
            for k in keys {
                failed.remove(&k);
            }
        }
        let slice_keys: Vec<usize> = lock(&ctx.shared.imports)
            .range(base..end)
            .map(|(&k, _)| k)
            .collect();
        if !slice_keys.is_empty() {
            let _ = ctx.synchronize_all();
            let mut removed_imps = Vec::with_capacity(slice_keys.len());
            {
                let mut imps = lock(&ctx.shared.imports);
                for k in slice_keys {
                    if let Some(imp) = imps.remove(&k) {
                        removed_imps.push(imp);
                    }
                }
            }
            for imp in removed_imps {
                lock(&ctx.shared.allocs).remove(&imp.address);
                sub_imported_host_bytes(imp.len);
                unsafe {
                    ctx.shared.device.destroy_buffer(imp.buffer, None);
                    ctx.shared.device.free_memory(imp.memory, None);
                }
            }
        }
    }
}

pub(crate) fn reap_for_shared(shared: &Arc<DeviceShared>) {
    for ctx in contexts() {
        if Arc::ptr_eq(&ctx.shared, shared) {
            ctx.reap_deferred();
        }
    }
}

/// `(total, available)` host RAM, honoring the `DK_INTEGRATED_RAM_CAP_MIB` simulation cap.
pub fn host_ram() -> (usize, usize) {
    let (mut total, mut avail, mut pu, mut pq) = (0usize, 0usize, 0usize, 0usize);
    unsafe {
        crate::cpu_stubs::dk_host_ram_info(&mut total, &mut avail, &mut pu, &mut pq);
    }
    if let Some(cap) = std::env::var("DK_INTEGRATED_RAM_CAP_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m > 0)
        .map(|m| m << 20)
    {
        avail = avail.min(cap);
        total = total.min(cap);
    }
    (total, avail)
}

/// Host RAM a unified-memory device may still take, after reserving
/// `clamp(total / 16, 2 GiB, 8 GiB)` (or `max(total / 16, 512 MiB)` below 16 GiB) for the OS.
pub fn unified_ram_safe_avail() -> usize {
    let (total, avail) = host_ram();
    let sixteenth = total / 16;
    let reserve = if total >= 16 << 30 {
        sixteenth.clamp(2 << 30, 8 << 30)
    } else {
        sixteenth.max(512 << 20)
    };
    avail.saturating_sub(reserve)
}

fn wddm_headroom_bytes() -> usize {
    std::env::var("DK_WDDM_HEADROOM_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m >= 32)
        .map(|m| m << 20)
        .unwrap_or(384 << 20)
}

pub(crate) fn pinned_quota_bytes(wddm: bool) -> usize {
    pinned_quota_for_total(host_ram().0, wddm)
}

/// The pinned-host quota for a host with `total` bytes of RAM (`hal.cu` `pinned_quota_bytes`).
pub(crate) fn pinned_quota_for_total(total: usize, wddm: bool) -> usize {
    if let Some(m) = std::env::var("DK_MAX_PINNED_HOST_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m > 0)
    {
        return m << 20;
    }
    if wddm {
        ((total / 100) * 35).max(128 << 20)
    } else {
        (total / 4) * 3
    }
}

/// WDDM NonLocal usage above the context baseline and the imported host aperture, i.e. device
/// memory WDDM has paged out to system RAM (`compute_wddm_vram_spill_bytes` in `hal.cu`).
/// Only host slices actually imported into Vulkan via `VK_EXT_external_memory_host` consume
/// WDDM `NonLocal` aperture; unimported `std::alloc` buffers stay in ordinary process heap.
fn wddm_spill_bytes(nonlocal_baseline: usize, raw_nonlocal_usage: u64) -> usize {
    let imported = IMPORTED_HOST_BYTES.load(Ordering::Relaxed);
    let imported_aligned = (imported + (GRANULARITY - 1)) & !(GRANULARITY - 1);
    let expected = nonlocal_baseline + imported_aligned + (32 << 20);
    (raw_nonlocal_usage as usize).saturating_sub(expected)
}

/// A host-visible buffer used to stage pageable copies.
pub(crate) struct Staging {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: usize,
}

// SAFETY: `ptr` is a persistent mapping of `memory`, owned by whoever holds the `Staging`.
unsafe impl Send for Staging {}

struct DeviceAlloc {
    /// Buffers at consecutive device addresses, each `span` bytes but the last. Allocations
    /// above the device's buffer size limit need more than one.
    buffers: Vec<vk::Buffer>,
    /// The memory behind `buffers`: one block they share, or one block each.
    memories: Vec<vk::DeviceMemory>,
    size: u64,
    span: u64,
    /// Imported pinned host memory is owned by the pinned-range registry, not by `dk_vmm_free`.
    imported: bool,
}

struct HostImport {
    len: usize,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
}

/// State shared by a device context and its streams.
pub struct DeviceShared {
    pub info: &'static PhysicalDeviceInfo,
    pub device: ash::Device,
    ext_host: Option<ash::ext::external_memory_host::Device>,
    families: Vec<u32>,
    staging_type: u32,
    allocs: Mutex<BTreeMap<u64, DeviceAlloc>>,
    staging_free: Mutex<Vec<Staging>>,
    imports: Mutex<BTreeMap<usize, HostImport>>,
    import_failed: Mutex<std::collections::BTreeSet<usize>>,
    pub caps: ShaderCaps,
    pub(crate) pipelines: Pipelines,
    /// Zeroed device memory that kernels read in place of an absent optional pointer.
    pub null_page: u64,
    /// Held while completed batches are taken off any stream of this device, so their host
    /// copies run in dependency order and each stream's oldest batch stays put meanwhile.
    pub(crate) retire: Mutex<()>,
    /// `bufferDeviceAddressCaptureReplay` is enabled, so an allocation above the memory
    /// allocation limit can place several memory blocks at consecutive device addresses.
    capture_replay: bool,
    /// Largest buffer `alloc_device` creates: the device's `maxBufferSize`, lowered by tests to
    /// exercise allocations that span buffers on any driver.
    pub(crate) buffer_limit: AtomicU64,
}

impl DeviceShared {
    fn pick_type(&self, bits: u32, prefs: &[vk::MemoryPropertyFlags]) -> Option<u32> {
        let mem = &self.info.memory;
        for want in prefs {
            for i in 0..mem.memory_type_count {
                let t = mem.memory_types[i as usize];
                if bits & (1 << i) != 0 && t.property_flags.contains(*want) {
                    return Some(i);
                }
            }
        }
        None
    }

    fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_import: bool,
    ) -> Result<vk::Buffer> {
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = vk::BufferCreateInfo::default().size(size).usage(usage);
        info = if self.families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families)
        } else {
            info.sharing_mode(vk::SharingMode::EXCLUSIVE)
        };
        if host_import {
            info = info.push_next(&mut ext);
        }
        Ok(unsafe { self.device.create_buffer(&info, None) }?)
    }

    fn device_usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    }

    /// Largest allocation the device can back: one memory block bound to several buffers, or
    /// with capture-replay addresses several blocks, as large as the budget admits.
    pub(crate) fn max_device_alloc(&self) -> u64 {
        if self.capture_replay {
            u64::MAX
        } else {
            self.info.max_memory_allocation_size
        }
    }

    /// Allocates `size` bytes of device memory and returns its buffer device address. Sizes
    /// above the buffer size limit get several buffers at consecutive device addresses, so
    /// kernels address the whole range from the returned pointer.
    fn alloc_device(&self, size: u64, unified: bool) -> std::result::Result<u64, i32> {
        let info = self.info;
        let max_buffer = self.buffer_limit.load(Ordering::Relaxed);
        let single = info.max_memory_allocation_size.min(max_buffer);
        if size <= single {
            return self.place(self.alloc_shared(size, size, unified)?);
        }
        if size > self.max_device_alloc() {
            return Err(code::TOO_LARGE);
        }
        let gran = GRANULARITY as u64;
        let shared = if size <= info.max_memory_allocation_size {
            self.alloc_shared(size, max_buffer / gran * gran, unified)
                .and_then(|a| self.place(a))
        } else {
            Err(code::TOO_LARGE)
        };
        match shared {
            Err(code::TOO_LARGE) if self.capture_replay => {
                self.place(self.alloc_replay(size, single / gran * gran, unified)?)
            }
            r => r,
        }
    }

    /// One memory block of `size` bytes bound to buffers of `span` bytes at consecutive offsets.
    fn alloc_shared(
        &self,
        size: u64,
        span: u64,
        unified: bool,
    ) -> std::result::Result<DeviceAlloc, i32> {
        let d = &self.device;
        let mut a = DeviceAlloc {
            buffers: Vec::new(),
            memories: Vec::new(),
            size,
            span,
            imported: false,
        };
        let (mut bits, mut end, mut off) = (u32::MAX, 0u64, 0u64);
        while off < size {
            let Ok(b) = self.create_buffer(span.min(size - off), Self::device_usage(), false)
            else {
                self.destroy_alloc(a);
                return Err(code::OUT_OF_MEMORY);
            };
            a.buffers.push(b);
            let req = unsafe { d.get_buffer_memory_requirements(b) };
            if off % req.alignment.max(1) != 0 {
                self.destroy_alloc(a);
                return Err(code::TOO_LARGE);
            }
            bits &= req.memory_type_bits;
            end = off + req.size;
            off += span;
        }
        let memory = match self.allocate(end, bits, unified, None) {
            Ok(m) => m,
            Err(c) => {
                self.destroy_alloc(a);
                return Err(c);
            }
        };
        a.memories.push(memory);
        for (k, &b) in a.buffers.iter().enumerate() {
            if unsafe { d.bind_buffer_memory(b, memory, k as u64 * span) }.is_err() {
                self.destroy_alloc(a);
                return Err(code::OUT_OF_MEMORY);
            }
        }
        Ok(a)
    }

    /// One memory block per `span` bytes, each placed with a capture-replay address directly
    /// below the next one. The last block is allocated first, wherever the driver puts it.
    fn alloc_replay(
        &self,
        size: u64,
        span: u64,
        unified: bool,
    ) -> std::result::Result<DeviceAlloc, i32> {
        let d = &self.device;
        let count = size.div_ceil(span) as usize;
        let mut a = DeviceAlloc {
            buffers: Vec::with_capacity(count),
            memories: Vec::with_capacity(count),
            size,
            span,
            imported: false,
        };
        let mut want = 0u64;
        for k in (0..count).rev() {
            let off = k as u64 * span;
            let Ok(b) = self.create_buffer(span.min(size - off), Self::device_usage(), false)
            else {
                self.destroy_alloc(a);
                return Err(code::OUT_OF_MEMORY);
            };
            a.buffers.push(b);
            let req = unsafe { d.get_buffer_memory_requirements(b) };
            let memory = match self.allocate(req.size, req.memory_type_bits, unified, Some(want)) {
                Ok(m) => m,
                Err(c) => {
                    self.destroy_alloc(a);
                    return Err(c);
                }
            };
            a.memories.push(memory);
            if unsafe { d.bind_buffer_memory(b, memory, 0) }.is_err() {
                self.destroy_alloc(a);
                return Err(code::OUT_OF_MEMORY);
            }
            let addr = unsafe {
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
            };
            match addr.checked_sub(span) {
                _ if want != 0 && addr != want => {
                    self.destroy_alloc(a);
                    return Err(code::TOO_LARGE);
                }
                Some(w) => want = w,
                None if k == 0 => {}
                None => {
                    self.destroy_alloc(a);
                    return Err(code::TOO_LARGE);
                }
            }
        }
        a.buffers.reverse();
        a.memories.reverse();
        Ok(a)
    }

    /// Allocates device-addressable memory of a type in `bits`, at the capture-replay address
    /// `replay` when given (0 lets the driver choose a replayable address).
    fn allocate(
        &self,
        size: u64,
        bits: u32,
        unified: bool,
        replay: Option<u64>,
    ) -> std::result::Result<vk::DeviceMemory, i32> {
        use vk::MemoryAllocateFlags as A;
        use vk::MemoryPropertyFlags as F;
        let prefs: &[F] = if unified {
            &[
                F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                F::DEVICE_LOCAL,
                F::HOST_VISIBLE | F::HOST_COHERENT,
            ]
        } else {
            &[F::DEVICE_LOCAL]
        };
        let ty = self.pick_type(bits, prefs).ok_or(code::OUT_OF_MEMORY)?;
        let flags = if replay.is_some() {
            A::DEVICE_ADDRESS | A::DEVICE_ADDRESS_CAPTURE_REPLAY
        } else {
            A::DEVICE_ADDRESS
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(flags);
        let mut at = vk::MemoryOpaqueCaptureAddressAllocateInfo::default()
            .opaque_capture_address(replay.unwrap_or(0));
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        if replay.is_some() {
            info = info.push_next(&mut at);
        }
        match unsafe { self.device.allocate_memory(&info, None) } {
            Ok(m) => Ok(m),
            Err(vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) => Err(code::TOO_LARGE),
            Err(_) => Err(code::OUT_OF_MEMORY),
        }
    }

    /// Registers `a` once its buffers sit at consecutive device addresses, and returns its base.
    fn place(&self, a: DeviceAlloc) -> std::result::Result<u64, i32> {
        let d = &self.device;
        let addr = |b: vk::Buffer| unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
        };
        let base = addr(a.buffers[0]);
        let consecutive = a
            .buffers
            .iter()
            .enumerate()
            .all(|(k, &b)| addr(b) == base + k as u64 * a.span);
        if !consecutive {
            self.destroy_alloc(a);
            return Err(code::TOO_LARGE);
        }
        lock(&self.allocs).insert(base, a);
        Ok(base)
    }

    fn take_alloc(&self, address: u64) -> Option<DeviceAlloc> {
        let mut allocs = lock(&self.allocs);
        if allocs.get(&address).is_some_and(|a| !a.imported) {
            allocs.remove(&address)
        } else {
            None
        }
    }

    fn destroy_alloc(&self, a: DeviceAlloc) {
        unsafe {
            for b in a.buffers {
                self.device.destroy_buffer(b, None);
            }
            for m in a.memories {
                self.device.free_memory(m, None);
            }
        }
    }

    /// The buffer holding device address `address`, and how many of the `len` bytes from
    /// there that buffer holds, when the whole range lies inside one live allocation.
    pub fn segment(&self, address: u64, len: usize) -> Option<(BufRef, usize)> {
        let allocs = lock(&self.allocs);
        let (&base, a) = allocs.range(..=address).next_back()?;
        // Offsets from `base`: capture-replay allocations can end at the top of the address
        // space, where `base + size` would overflow.
        let off = address - base;
        if off.checked_add(len as u64).is_none_or(|end| end > a.size) {
            return None;
        }
        let k = (off / a.span).min(a.buffers.len() as u64 - 1);
        let start = base + k * a.span;
        let held = (a.span - (address - start)).min(len as u64) as usize;
        Some((
            BufRef {
                buffer: a.buffers[k as usize],
                offset: address - start,
            },
            held,
        ))
    }

    /// Maps a device address range back to the buffer that contains it.
    pub fn resolve(&self, address: u64, len: usize) -> Option<BufRef> {
        self.segment(address, len)
            .filter(|&(_, held)| held == len)
            .map(|(b, _)| b)
    }

    fn host_import_slice_cap(&self) -> usize {
        let max_buf = usize::try_from(self.info.max_buffer_size).unwrap_or(usize::MAX);
        let max_mem = usize::try_from(self.info.max_memory_allocation_size).unwrap_or(usize::MAX);
        let raw = HOST_IMPORT_SLICE_BYTES.min(max_buf).min(max_mem);
        let aligned = (raw / PINNED_ALIGN) * PINNED_ALIGN;
        aligned.max(PINNED_ALIGN)
    }

    fn import_or_get_slice(
        &self,
        ext: &ash::ext::external_memory_host::Device,
        slice_base: usize,
        slice_len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        let mut imports = lock(&self.imports);
        if let Some(imp) = imports.get(&slice_base) {
            return Some((imp.buffer, imp.address));
        }
        if lock(&self.import_failed).contains(&slice_base) {
            return None;
        }
        let imp = match unsafe { self.import_host(ext, slice_base, slice_len) } {
            Ok(i) => i,
            Err(_) => {
                lock(&self.import_failed).insert(slice_base);
                return None;
            }
        };
        let buf = imp.buffer;
        let addr = imp.address;
        IMPORTED_HOST_BYTES.fetch_add(imp.len, Ordering::Relaxed);
        lock(&self.allocs).insert(
            imp.address,
            DeviceAlloc {
                buffers: vec![imp.buffer],
                memories: vec![imp.memory],
                size: imp.len as u64,
                span: imp.len as u64,
                imported: true,
            },
        );
        imports.insert(slice_base, imp);
        Some((buf, addr))
    }

    /// Returns imported `<= 1 GiB` `VkBuffer` slices covering `[ptr .. ptr + len)` inside a
    /// registered pinned host range, lazily importing touched slices via
    /// `VK_EXT_external_memory_host`. `None` means the range is pageable or cannot be imported,
    /// so copies go through staging.
    pub(crate) fn host_buffer_slices(&self, ptr: usize, len: usize) -> Option<Vec<(BufRef, usize)>> {
        if len == 0 {
            return None;
        }
        let ext = self.ext_host.as_ref()?;
        let (base, range_len) = {
            let r = lock(pinned_ranges());
            let (&b, &l) = r.range(..=ptr).next_back()?;
            (ptr.checked_add(len)? <= b.checked_add(l)?).then_some((b, l))?
        };
        let slice_cap = self.host_import_slice_cap();
        let mut out = Vec::new();
        let mut cur = ptr;
        let end = ptr + len;
        while cur < end {
            let rel = cur - base;
            let slice_idx = rel / slice_cap;
            let slice_off = slice_idx * slice_cap;
            let slice_base = base + slice_off;
            let slice_len = (range_len - slice_off).min(slice_cap);
            let in_slice_off = cur - slice_base;
            let sub_len = (end - cur).min(slice_len - in_slice_off);
            let (buffer, _) = self.import_or_get_slice(ext, slice_base, slice_len)?;
            out.push((
                BufRef {
                    buffer,
                    offset: in_slice_off as u64,
                },
                sub_len,
            ));
            cur += sub_len;
        }
        Some(out)
    }

    /// Returns a single buffer view of pinned host memory when `[ptr .. ptr + len)` fits within
    /// one imported host slice.
    pub fn host_buffer(&self, ptr: usize, len: usize) -> Option<BufRef> {
        let slices = self.host_buffer_slices(ptr, len.max(1))?;
        (slices.len() == 1).then(|| slices[0].0)
    }

    /// Device address of pinned host memory, for kernels that read host memory directly.
    pub fn host_device_address(&self, ptr: usize, len: usize) -> Option<u64> {
        let slices = self.host_buffer_slices(ptr, len.max(1))?;
        if slices.len() != 1 {
            return None;
        }
        let imports = lock(&self.imports);
        let (&slice_base, imp) = imports.range(..=ptr).next_back()?;
        (ptr + len <= slice_base + imp.len).then_some(imp.address + (ptr - slice_base) as u64)
    }

    unsafe fn import_host(
        &self,
        ext: &ash::ext::external_memory_host::Device,
        base: usize,
        len: usize,
    ) -> Result<HostImport> {
        // RADV and ANV accept a larger import without an error and then copy wrong bytes from
        // past the limit, so such a range is staged instead.
        let limit = self.info.max_memory_allocation_size.min(self.info.max_buffer_size);
        if len as u64 > limit {
            bail!("pinned range of {len} bytes exceeds the device's {limit}-byte buffer limit");
        }
        let d = &self.device;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let rc = (ext.fp().get_memory_host_pointer_properties_ext)(
            d.handle(),
            handle_type,
            base as *const std::ffi::c_void,
            &mut props,
        );
        if rc != vk::Result::SUCCESS {
            bail!("vkGetMemoryHostPointerPropertiesEXT failed: {rc}");
        }
        let buffer = self.create_buffer(len as u64, Self::device_usage(), true)?;
        let req = d.get_buffer_memory_requirements(buffer);
        let Some(ty) = self.pick_type(
            req.memory_type_bits & props.memory_type_bits,
            &[vk::MemoryPropertyFlags::HOST_VISIBLE],
        ) else {
            d.destroy_buffer(buffer, None);
            bail!("no memory type can import host memory");
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(base as *mut std::ffi::c_void);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags);
        let memory = match d.allocate_memory(&info, None) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buffer, None);
                bail!("host memory import failed: {e}");
            }
        };
        if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            bail!("binding imported host memory failed: {e}");
        }
        let address =
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        Ok(HostImport {
            len,
            buffer,
            memory,
            address,
        })
    }

    pub(crate) fn acquire_staging(&self, len: usize) -> Result<Staging> {
        {
            let mut free = lock(&self.staging_free);
            if let Some(i) = free
                .iter()
                .position(|s| s.size >= len && s.size <= len.max(256 << 10) * 2)
            {
                return Ok(free.swap_remove(i));
            }
        }
        let size = len.max(256 << 10).next_power_of_two();
        let d = &self.device;
        let buffer = self.create_buffer(
            size as u64,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            false,
        )?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        if req.memory_type_bits & (1 << self.staging_type) == 0 {
            unsafe { d.destroy_buffer(buffer, None) };
            bail!("staging buffer cannot use the host-visible memory type");
        }
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(self.staging_type);
        let memory = unsafe { d.allocate_memory(&info, None) }.map_err(|e| {
            unsafe { d.destroy_buffer(buffer, None) };
            anyhow!("staging allocation of {size} bytes failed: {e}")
        })?;
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|_| d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
        };
        match mapped {
            Ok(ptr) => Ok(Staging {
                buffer,
                memory,
                ptr: ptr as *mut u8,
                size,
            }),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                bail!("mapping staging memory failed: {e}")
            }
        }
    }

    pub(crate) fn release_staging(&self, list: Vec<Staging>) {
        if list.is_empty() {
            return;
        }
        let mut free = lock(&self.staging_free);
        for s in list {
            let kept: usize = free.iter().map(|x| x.size).sum();
            if kept + s.size <= STAGING_POOL_MAX_BYTES {
                free.push(s);
            } else {
                unsafe {
                    self.device.destroy_buffer(s.buffer, None);
                    self.device.free_memory(s.memory, None);
                }
            }
        }
    }
}

impl Drop for DeviceShared {
    fn drop(&mut self) {
        let d = &self.device;
        unsafe {
            let _ = d.device_wait_idle();
            for s in lock(&self.staging_free).drain(..) {
                d.destroy_buffer(s.buffer, None);
                d.free_memory(s.memory, None);
            }
            for (_, a) in std::mem::take(&mut *lock(&self.allocs)) {
                self.destroy_alloc(a);
            }
            self.pipelines.destroy(d);
            d.destroy_device(None);
        }
    }
}

struct Accounting {
    budget: usize,
    allocated: usize,
    peak: usize,
}

/// An opened Vulkan device with a compute stream and a DMA stream.
pub struct DeviceContext {
    pub shared: Arc<DeviceShared>,
    pub compute: Arc<Stream>,
    pub dma: Arc<Stream>,
    ordinal: usize,
    is_unified: bool,
    heap: usize,
    heap_baseline_usage: u64,
    context_overhead: usize,
    acct: Mutex<Accounting>,
    wddm: Option<wddm::Adapter>,
    wddm_headroom: usize,
    nonlocal_baseline: usize,
    workspace: Mutex<(u64, usize)>,
    deferred: Mutex<Vec<(DeviceAlloc, u64, u64)>>,
}

/// The device's default subgroup size and whether compute shaders get clustered subgroup
/// operations with subgroups of at least 8 invocations (see `ShaderCaps::subgroup_clustered`).
fn subgroup_caps(info: &PhysicalDeviceInfo) -> (u32, bool) {
    let Ok(inst) = instance() else {
        return (0, false);
    };
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut s13 = vk::PhysicalDeviceVulkan13Properties::default();
    let is13 = info.api_version >= vk::API_VERSION_1_3;
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
    if is13 {
        props = props.push_next(&mut s13);
    }
    unsafe {
        inst.instance
            .get_physical_device_properties2(info.handle, &mut props)
    };
    // Without subgroup size control the driver compiles with its default size.
    let min_size = if is13 {
        s13.min_subgroup_size
    } else {
        sub.subgroup_size
    };
    let clustered = sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && sub
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::CLUSTERED)
        && min_size >= 8;
    (sub.subgroup_size, clustered)
}

fn pick_families(fams: &[vk::QueueFamilyProperties]) -> Option<(u32, u32, u32)> {
    let has = |f: &vk::QueueFamilyProperties, q: vk::QueueFlags| {
        f.queue_flags.contains(q) && f.queue_count > 0
    };
    let compute =
        fams.iter()
            .position(|f| has(f, vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .or_else(|| fams.iter().position(|f| has(f, vk::QueueFlags::COMPUTE)))? as u32;
    let dedicated = fams.iter().position(|f| {
        has(f, vk::QueueFlags::TRANSFER)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
    });
    Some(match dedicated {
        Some(i) => (compute, i as u32, 0),
        None if fams[compute as usize].queue_count >= 2 => (compute, compute, 1),
        None => (compute, compute, 0),
    })
}

/// Picks the device-local heap that backs allocations (the largest one).
fn pick_heap(info: &PhysicalDeviceInfo) -> usize {
    let mem = &info.memory;
    (0..mem.memory_heap_count as usize)
        .filter(|&h| {
            mem.memory_heaps[h]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .max_by_key(|&h| mem.memory_heaps[h].size)
        .unwrap_or(0)
}

fn query_heap_budget(info: &PhysicalDeviceInfo, heap: usize) -> Option<(u64, u64)> {
    if !info.has_memory_budget {
        return None;
    }
    let inst = instance().ok()?;
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe {
        inst.instance
            .get_physical_device_memory_properties2(info.handle, &mut props)
    };
    Some((budget.heap_budget[heap], budget.heap_usage[heap]))
}

impl DeviceContext {
    /// Opens device `ordinal` with a VRAM budget of `budget_bytes`.
    pub fn open(ordinal: usize, budget_bytes: usize) -> Result<Arc<Self>> {
        let inst = instance()?;
        let info = inst.devices.get(ordinal).ok_or_else(|| {
            anyhow!(
                "Vulkan device {ordinal} does not exist ({} visible)",
                inst.devices.len()
            )
        })?;
        let (cf, df, di) = pick_families(&info.queue_families)
            .ok_or_else(|| anyhow!("Vulkan device '{}' has no compute queue", info.name))?;
        let heap = pick_heap(info);
        let usage_before = query_heap_budget(info, heap).map(|b| b.1).unwrap_or(0);

        let prio = [1.0f32, 1.0];
        let mut queue_infos = vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(cf)
            .queue_priorities(if df == cf && di == 1 {
                &prio[..2]
            } else {
                &prio[..1]
            })];
        if df != cf {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(df)
                    .queue_priorities(&prio[..1]),
            );
        }

        let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
        let is13 = info.api_version >= vk::API_VERSION_1_3;
        let mut caps;
        let capture_replay;
        let device = {
            let mut q = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut s11)
                .push_next(&mut s12);
            if is13 {
                q = q.push_next(&mut s13);
            }
            unsafe {
                inst.instance
                    .get_physical_device_features2(info.handle, &mut q)
            };
            let base = q.features;
            let (sub_size, sub_clustered) = subgroup_caps(info);
            caps = ShaderCaps {
                int64: base.shader_int64 != 0,
                int16: base.shader_int16 != 0,
                storage16: s11.storage_buffer16_bit_access != 0,
                storage8: s12.storage_buffer8_bit_access != 0,
                float16: s12.shader_float16 != 0,
                int8: s12.shader_int8 != 0,
                subgroup_size: sub_size,
                // DINKSTER_VULKAN_SUBGROUP_OPS=0 keeps the shared-memory reductions, for
                // comparing both variants on one device.
                subgroup_clustered: sub_clustered
                    && std::env::var("DINKSTER_VULKAN_SUBGROUP_OPS").as_deref() != Ok("0"),
                coop_f16: false,
                coop_bf16: false,
            };
            // Cooperative-matrix kernels use the Vulkan memory model (subgroup scopes) and FP16
            // or BF16 arithmetic types. DINKSTER_VULKAN_COOP_MATRIX=0 keeps the portable
            // kernels, for comparing both variants on one device.
            // The 64x64 tile kernel needs at least four subgroups per 256-invocation workgroup
            // and 20 KiB of shared memory.
            let coop_wanted = std::env::var("DINKSTER_VULKAN_COOP_MATRIX").as_deref() != Ok("0")
                && s12.vulkan_memory_model != 0
                && (1..=64).contains(&caps.subgroup_size)
                && info.limits.max_compute_shared_memory_size >= 20 << 10;
            let coop = info.coop_matrix;
            let use_coop = coop_wanted && (coop.f16 || coop.bf16);
            caps.coop_f16 = use_coop && coop.f16 && s12.shader_float16 != 0;
            caps.coop_bf16 = use_coop && coop.bf16;
            let mut f = vk::PhysicalDeviceFeatures::default()
                .shader_int64(base.shader_int64 != 0)
                .shader_int16(base.shader_int16 != 0);
            f.shader_float64 = base.shader_float64;
            // Capture-replay addresses are only needed where one memory block cannot exceed
            // the buffer size limit (RADV), so other drivers keep their default placement.
            capture_replay = s12.buffer_device_address_capture_replay != 0
                && info.max_memory_allocation_size <= info.max_buffer_size;
            let mut e11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(s11.storage_buffer16_bit_access != 0);
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .timeline_semaphore(true)
                .shader_float16(s12.shader_float16 != 0)
                .shader_int8(s12.shader_int8 != 0)
                .storage_buffer8_bit_access(s12.storage_buffer8_bit_access != 0)
                .vulkan_memory_model(s12.vulkan_memory_model != 0)
                .vulkan_memory_model_device_scope(s12.vulkan_memory_model_device_scope != 0)
                .scalar_block_layout(s12.scalar_block_layout != 0)
                .buffer_device_address_capture_replay(capture_replay);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(s13.subgroup_size_control != 0)
                .compute_full_subgroups(s13.compute_full_subgroups != 0)
                .maintenance4(s13.maintenance4 != 0);
            let mut exts = Vec::new();
            if info.has_memory_budget {
                exts.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if info.has_external_memory_host {
                exts.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let mut coop_e =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut bf16_e = Bfloat16Features {
                shader_bfloat16_type: 1,
                shader_bfloat16_cooperative_matrix: 1,
                ..Default::default()
            };
            if use_coop {
                exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if caps.coop_bf16 {
                exts.push(BFLOAT16_EXTENSION.as_ptr());
            }
            let mut ci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&exts)
                .enabled_features(&f)
                .push_next(&mut e11)
                .push_next(&mut e12);
            if is13 {
                ci = ci.push_next(&mut e13);
            }
            if use_coop {
                ci = ci.push_next(&mut coop_e);
            }
            if caps.coop_bf16 {
                bf16_e.p_next = ci.p_next as *mut std::ffi::c_void;
                ci.p_next = &bf16_e as *const Bfloat16Features as *const std::ffi::c_void;
            }
            unsafe { inst.instance.create_device(info.handle, &ci, None) }
                .with_context(|| format!("vkCreateDevice failed on '{}'", info.name))?
        };
        Self::finish(
            info,
            device,
            caps,
            capture_replay,
            (cf, df, di),
            heap,
            usage_before,
            ordinal,
            budget_bytes,
        )
    }

    fn finish(
        info: &'static PhysicalDeviceInfo,
        device: ash::Device,
        caps: ShaderCaps,
        capture_replay: bool,
        (cf, df, di): (u32, u32, u32),
        heap: usize,
        usage_before: u64,
        ordinal: usize,
        mut budget_bytes: usize,
    ) -> Result<Arc<Self>> {
        let inst = instance()?;
        let ext_host = info
            .has_external_memory_host
            .then(|| ash::ext::external_memory_host::Device::new(&inst.instance, &device));
        let mut families = vec![cf];
        if df != cf {
            families.push(df);
        }
        use vk::MemoryPropertyFlags as F;
        let staging_prefs = [
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::HOST_VISIBLE | F::HOST_COHERENT,
        ];
        let pipelines = match Pipelines::new(&device) {
            Ok(p) => p,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(e);
            }
        };
        let mut shared = DeviceShared {
            info,
            device,
            ext_host,
            families,
            staging_type: 0,
            allocs: Mutex::new(BTreeMap::new()),
            staging_free: Mutex::new(Vec::new()),
            imports: Mutex::new(BTreeMap::new()),
            import_failed: Mutex::new(std::collections::BTreeSet::new()),
            caps,
            pipelines,
            null_page: 0,
            retire: Mutex::new(()),
            capture_replay,
            buffer_limit: AtomicU64::new(info.max_buffer_size),
        };
        // Prefer host memory that is not device-local, so staging never competes with the
        // small BAR heap of discrete GPUs.
        let mem = &info.memory;
        let not_local: u32 = (0..mem.memory_type_count)
            .filter(|&i| {
                !mem.memory_types[i as usize]
                    .property_flags
                    .contains(F::DEVICE_LOCAL)
            })
            .fold(0, |acc, i| acc | (1 << i));
        shared.staging_type = shared
            .pick_type(not_local, &staging_prefs)
            .or_else(|| shared.pick_type(u32::MAX, &staging_prefs))
            .ok_or_else(|| anyhow!("Vulkan device '{}' has no host-visible memory", info.name))?;
        shared.null_page = shared
            .alloc_device(NULL_PAGE_BYTES as u64, info.is_unified_memory())
            .map_err(|c| anyhow!("Vulkan null page allocation failed ({c})"))?;
        let shared = Arc::new(shared);

        let cq = unsafe { shared.device.get_device_queue(cf, 0) };
        let compute_slot = Arc::new(QueueSlot {
            family: cf,
            queue: Mutex::new(cq),
        });
        let dma_slot = if df == cf && di == 0 {
            Arc::clone(&compute_slot)
        } else {
            Arc::new(QueueSlot {
                family: df,
                queue: Mutex::new(unsafe { shared.device.get_device_queue(df, di) }),
            })
        };
        let compute = Stream::new(Arc::clone(&shared), compute_slot)?;
        let dma = Stream::new(Arc::clone(&shared), dma_slot)?;
        compute.memset(shared.null_page, 0, NULL_PAGE_BYTES)?;
        compute.synchronize()?;

        let is_unified = info.is_unified_memory();
        let wddm_headroom = wddm_headroom_bytes();
        let wddm = wddm::Adapter::open(info.luid, info.pci);
        let mut nonlocal_baseline = 0usize;
        if let Some(seg) = wddm.as_ref().and_then(|a| a.query()) {
            nonlocal_baseline = seg.nonlocal.current_usage as usize;
            let wddm_budget = if is_unified {
                seg.local.budget + seg.nonlocal.budget
            } else {
                seg.local.budget
            } as usize;
            if wddm_budget > 0 {
                let safe = wddm_budget.saturating_sub(wddm_headroom).max(1);
                budget_bytes = budget_bytes.min(safe);
            }
        }
        let heap_now = query_heap_budget(info, heap);
        if let (Some((hb, _)), None, false) = (heap_now, wddm.as_ref(), is_unified) {
            budget_bytes = budget_bytes.min((hb as usize).saturating_sub(128 << 20).max(1));
        }
        if is_unified {
            let safe = unified_ram_safe_avail();
            if safe > 0 {
                budget_bytes = budget_bytes.min(safe);
            }
        }
        let heap_baseline_usage = usage_before;
        let measured = heap_now
            .map(|b| b.1)
            .unwrap_or(0)
            .saturating_sub(usage_before) as usize;
        let context_overhead = measured + (64 << 20);
        if context_overhead > budget_bytes {
            bail!(
                "Vulkan device '{}': budget {budget_bytes} bytes cannot hold the {context_overhead}-byte context",
                info.name
            );
        }

        let ctx = Arc::new(Self {
            shared,
            compute,
            dma,
            ordinal,
            is_unified,
            heap,
            heap_baseline_usage,
            context_overhead,
            acct: Mutex::new(Accounting {
                budget: budget_bytes,
                allocated: context_overhead,
                peak: context_overhead,
            }),
            wddm,
            wddm_headroom,
            nonlocal_baseline,
            workspace: Mutex::new((0, 0)),
            deferred: Mutex::new(Vec::new()),
        });
        let ws_bytes = if budget_bytes >= 4 << 30 {
            64 << 20
        } else {
            32 << 20
        };
        let ws = ctx
            .alloc(ws_bytes)
            .map_err(|c| anyhow!("allocating the {ws_bytes}-byte workspace failed ({c})"))?;
        *lock(&ctx.workspace) = (ws.0, ws_bytes);
        lock(live_contexts()).push(Arc::downgrade(&ctx));
        Ok(ctx)
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub fn name(&self) -> &str {
        &self.shared.info.name
    }

    pub fn is_unified_memory(&self) -> bool {
        self.is_unified
    }

    pub fn granularity(&self) -> usize {
        GRANULARITY
    }

    /// Largest single device buffer allocation that can be mapped and bound as a storage buffer.
    pub fn max_single_alloc_bytes(&self) -> usize {
        let info = self.shared.info;
        let max_buf = info.max_buffer_size.max(1);
        let max_mem = info.max_memory_allocation_size.max(1);
        let max_ssbo = u64::from(info.limits.max_storage_buffer_range).max(1);
        let raw = usize::try_from(max_buf.min(max_mem).min(max_ssbo)).unwrap_or(usize::MAX);
        if raw >= GRANULARITY {
            (raw / GRANULARITY) * GRANULARITY
        } else {
            raw
        }
    }

    pub fn context_overhead_bytes(&self) -> usize {
        self.context_overhead
    }

    pub fn workspace(&self) -> (u64, usize) {
        *lock(&self.workspace)
    }

    pub fn budget_bytes(&self) -> usize {
        lock(&self.acct).budget
    }

    pub fn allocated_bytes(&self) -> usize {
        lock(&self.acct).allocated
    }

    pub fn peak_bytes(&self) -> usize {
        lock(&self.acct).peak
    }

    pub fn reset_peak(&self) {
        let mut a = lock(&self.acct);
        a.peak = a.allocated;
    }

    pub fn wddm_mode(&self) -> WddmDriverMode {
        match self.wddm.as_ref().map(|a| a.mode) {
            Some(wddm::Mode::Windows) => WddmDriverMode::WindowsD3dkmt,
            Some(wddm::Mode::Wsl2) => WddmDriverMode::Wsl2DxgD3dkmt,
            None => WddmDriverMode::None,
        }
    }

    /// `(heap_budget, heap_usage)` of the device-local heap from `VK_EXT_memory_budget`.
    pub fn heap_budget(&self) -> Option<(u64, u64)> {
        query_heap_budget(self.shared.info, self.heap)
    }

    /// Sets the VRAM budget, clamped to the WDDM Local segment budget minus headroom.
    pub fn set_budget(&self, mut bytes: usize) {
        if bytes == 0 {
            return;
        }
        if let Some(seg) = self.wddm.as_ref().and_then(|a| a.query()) {
            if seg.local.budget > 0 {
                let safe = (seg.local.budget as usize)
                    .saturating_sub(self.wddm_headroom)
                    .max(1);
                bytes = bytes.min(safe);
            }
        }
        lock(&self.acct).budget = bytes;
    }

    /// Largest request [`DeviceContext::alloc`] can map as one buffer: the device's allocation
    /// and buffer size limits, rounded down to the allocation granularity.
    pub fn max_alloc_bytes(&self) -> usize {
        let info = &self.shared.info;
        let max_buffer = self.shared.buffer_limit.load(Ordering::Relaxed);
        let limit = info.max_memory_allocation_size.min(max_buffer);
        (limit.min(usize::MAX as u64) as usize) / GRANULARITY * GRANULARITY
    }

    /// Budgeted allocation with zero-spill admission. Returns `(device_address, mapped_bytes)`
    /// or one of the `code` values, which match `dk_vmm_alloc` in `hal.cu`.
    pub fn alloc(&self, req: usize) -> std::result::Result<(u64, usize), i32> {
        self.reap_deferred();
        let Some(aligned) = req.max(256).div_ceil(GRANULARITY).checked_mul(GRANULARITY) else {
            return Err(code::TOO_LARGE);
        };
        // No amount of freed memory admits a block the device cannot allocate at all.
        if aligned as u64 > self.shared.max_device_alloc() {
            return Err(code::TOO_LARGE);
        }
        let mut pre_nonlocal = self.nonlocal_baseline as u64;
        if let Some(seg) = self.wddm.as_ref().and_then(|a| a.query()) {
            pre_nonlocal = seg.nonlocal.current_usage;
            let guard = (self.wddm_headroom / 2).max(64 << 20);
            if wddm_spill_bytes(self.nonlocal_baseline, seg.nonlocal.current_usage) > 0
                || (seg.local.budget > 0
                    && seg.local.current_usage as usize + aligned + guard
                        > seg.local.budget as usize)
            {
                return Err(code::SPILL_GUARD);
            }
        }
        if let Some((hb, hu)) = self.heap_budget() {
            let guard = if self.wddm.is_some() {
                (self.wddm_headroom / 2).max(96 << 20)
            } else {
                64 << 20
            };
            if hu as usize + aligned + guard > hb as usize {
                return Err(code::SPILL_GUARD);
            }
        }
        if self.is_unified && aligned > unified_ram_safe_avail() {
            return Err(code::SPILL_GUARD);
        }
        {
            let mut a = lock(&self.acct);
            if a.allocated + aligned > a.budget {
                return Err(code::OVER_BUDGET);
            }
            a.allocated += aligned;
            a.peak = a.peak.max(a.allocated);
        }
        let undo = |c: i32| {
            lock(&self.acct).allocated -= aligned;
            c
        };
        let address = self
            .shared
            .alloc_device(aligned as u64, self.is_unified)
            .map_err(undo)?;
        if let Some(seg) = self.wddm.as_ref().and_then(|a| a.query()) {
            if seg.nonlocal.current_usage > pre_nonlocal + (4 << 20) {
                if let Some(a) = self.shared.take_alloc(address) {
                    self.shared.destroy_alloc(a);
                }
                return Err(undo(code::SPILL_GUARD));
            }
        }
        Ok((address, aligned))
    }

    /// Releases an allocation. Its memory is destroyed once every command already issued on
    /// either stream has completed, so freeing right after enqueuing work stays safe.
    pub fn free(&self, address: u64, mapped_bytes: usize) {
        let Some(a) = self.shared.take_alloc(address) else {
            return;
        };
        {
            let mut acct = lock(&self.acct);
            acct.allocated = acct.allocated.saturating_sub(mapped_bytes);
        }
        let cv = self.compute.flush().unwrap_or(0);
        let dv = self.dma.flush().unwrap_or(0);
        lock(&self.deferred).push((a, cv, dv));
        self.reap_deferred();
    }

    fn reap_deferred(&self) {
        let mut list = lock(&self.deferred);
        if list.is_empty() {
            return;
        }
        let (cdone, ddone) = (self.compute.completed_value(), self.dma.completed_value());
        let mut keep = Vec::with_capacity(list.len());
        for (a, cv, dv) in list.drain(..) {
            if cv <= cdone && dv <= ddone {
                self.shared.destroy_alloc(a);
            } else {
                keep.push((a, cv, dv));
            }
        }
        *list = keep;
    }

    pub fn synchronize_all(&self) -> Result<()> {
        let r1 = self.compute.synchronize();
        let r2 = self.dma.synchronize();
        self.reap_deferred();
        r1.and(r2)
    }

    /// Device memory in use as reported by the driver, minus what existed when the context
    /// opened (the NVML delta of the CUDA path); the accounted total without `memory_budget`.
    pub fn hardware_used_delta_bytes(&self) -> usize {
        match self.heap_budget() {
            Some((_, usage)) => usage.saturating_sub(self.heap_baseline_usage) as usize,
            None => self.allocated_bytes(),
        }
    }

    /// Physically free device memory that can be allocated without spilling.
    pub fn free_hardware_bytes(&self) -> usize {
        self.reap_deferred();
        let safety = if self.wddm.is_some() {
            self.wddm_headroom
        } else {
            128 << 20
        };
        let mut best = usize::MAX;
        if let Some((hb, hu)) = self.heap_budget() {
            best = (hb.saturating_sub(hu) as usize).saturating_sub(safety);
        }
        if let Some(seg) = self.wddm.as_ref().and_then(|a| a.query()) {
            if !self.is_unified {
                if wddm_spill_bytes(self.nonlocal_baseline, seg.nonlocal.current_usage) > 0 {
                    best = 0;
                } else {
                    let used = seg.local.current_usage as usize + self.wddm_headroom;
                    best = best.min((seg.local.budget as usize).saturating_sub(used));
                }
            } else {
                let budget = (seg.local.budget + seg.nonlocal.budget) as usize;
                let used = (seg.local.current_usage + seg.nonlocal.current_usage) as usize
                    + self.wddm_headroom;
                if budget > 0 {
                    best = best.min(budget.saturating_sub(used));
                }
            }
        }
        if self.is_unified {
            best = best.min(unified_ram_safe_avail());
        }
        if best == usize::MAX {
            let a = lock(&self.acct);
            a.budget.saturating_sub(a.allocated)
        } else {
            best
        }
    }

    /// Hardware-neutral telemetry in the shape the CUDA path reports.
    pub fn telemetry(&self) -> CudaMemoryTelemetry {
        self.reap_deferred();
        let wddm_mode = self.wddm_mode();
        let pinned = PINNED_HOST_BYTES.load(Ordering::Relaxed);
        let mut t = CudaMemoryTelemetry {
            wddm_mode,
            is_integrated: self.is_unified,
            is_tcc: false,
            free_hardware_vram_bytes: self.free_hardware_bytes(),
            pinned_host_bytes: pinned,
            pinned_quota_bytes: pinned_quota_bytes(wddm_mode.is_wddm()),
            ..Default::default()
        };
        let seg = self.wddm.as_ref().and_then(|a| a.query());
        match seg {
            Some(seg) if !self.is_unified => {
                t.local_budget_bytes = seg.local.budget as usize;
                t.local_usage_bytes = seg.local.current_usage as usize;
                t.nonlocal_budget_bytes = seg.nonlocal.budget as usize;
                t.nonlocal_spill_bytes =
                    wddm_spill_bytes(self.nonlocal_baseline, seg.nonlocal.current_usage);
            }
            _ if self.is_unified => {
                let used = self.allocated_bytes();
                t.local_budget_bytes = used + unified_ram_safe_avail();
                t.local_usage_bytes = used;
            }
            _ => {
                t.local_budget_bytes = self.budget_bytes();
                t.local_usage_bytes = self.hardware_used_delta_bytes();
            }
        }
        t
    }

    /// Bytes that must be demoted from device memory right now to stay within the budget and
    /// avoid spilling: the CUDA rule, plus the `VK_EXT_memory_budget` heap check that catches
    /// external pressure on discrete GPUs outside WDDM.
    pub fn pressure_deficit(&self, min_free_headroom: usize) -> usize {
        self.reap_deferred();
        let (used, budget) = {
            let a = lock(&self.acct);
            (a.allocated, a.budget)
        };
        let mut deficit = used.saturating_sub(budget);
        let tel = self.telemetry();
        if tel.wddm_mode.is_wddm() {
            if tel.nonlocal_spill_bytes > (2 << 20) {
                deficit = deficit.max(tel.nonlocal_spill_bytes + min_free_headroom);
            }
            if tel.local_budget_bytes > 0 {
                let need = tel.local_usage_bytes + min_free_headroom;
                deficit = deficit.max(need.saturating_sub(tel.local_budget_bytes));
            }
            if tel.free_hardware_vram_bytes == 0 {
                deficit = deficit.max(min_free_headroom.max(64 << 20));
            }
        } else if let Some((hb, hu)) = self.heap_budget() {
            let need = hu as usize + min_free_headroom;
            deficit = deficit.max(need.saturating_sub(hb as usize));
        }
        if tel.is_integrated && tel.free_hardware_vram_bytes < min_free_headroom {
            deficit = deficit.max(min_free_headroom - tel.free_hardware_vram_bytes);
        }
        deficit
    }

    /// Resolves a device address range to `(buffer, offset)`.
    pub fn resolve(&self, address: u64, len: usize) -> Result<BufRef> {
        self.shared.resolve(address, len).ok_or_else(|| {
            anyhow!(
                "0x{address:x}+{len} is not inside a live allocation of Vulkan device {}",
                self.ordinal
            )
        })
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        let _ = self.synchronize_all();
        let (ws, _) = *lock(&self.workspace);
        if let Some(a) = self.shared.take_alloc(ws) {
            self.shared.destroy_alloc(a);
        }
        for (a, _, _) in lock(&self.deferred).drain(..) {
            self.shared.destroy_alloc(a);
        }
        for (_, imp) in std::mem::take(&mut *lock(&self.shared.imports)) {
            lock(&self.shared.allocs).remove(&imp.address);
            sub_imported_host_bytes(imp.len);
            unsafe {
                self.shared.device.destroy_buffer(imp.buffer, None);
                self.shared.device.free_memory(imp.memory, None);
            }
        }
    }
}
