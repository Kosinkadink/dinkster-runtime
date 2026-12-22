//! Reclaim CPU tensors independently of the device weights in a mixed model.
use anyhow::Result;
use dinkster_hal::{CudaBackend, HostRamPool, HostRamReclaimer};
use dinkster_nn::shared_host::DiskSourceStamp;
use dinkster_safetensors::SafetensorsFile;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// CPU and CUDA pack each checkpoint block in its own huge-page mapping.
pub(crate) fn mapped_blocks(caps: &[usize]) -> usize {
    caps.iter().map(|n| n.next_multiple_of(2 << 20)).sum()
}

pub(crate) fn decoder_capacity(caps: &[usize]) -> (usize, usize, usize) {
    let blocks = mapped_blocks(caps);
    let scratch = mapped_blocks(std::slice::from_ref(caps.iter().max().unwrap()));
    (blocks + dinkster_safetensors::OpenFileReadAhead::host_capacity(), blocks, scratch)
}

/// Device streaming already packs one block at a time. Host execution instead
/// maps every block in a range at once, so split only that path under pressure.
pub(crate) fn staging_ranges(backend: &CudaBackend, caps: &[usize]) -> Vec<std::ops::Range<usize>> {
    let limit = if backend.computes_in_host_memory() && backend.requires_host_grants() {
        HostRamPool::global().optional_room_bytes()
    } else {
        usize::MAX
    };
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut remaining = limit;
    for (i, cap) in caps.iter().enumerate() {
        let bytes = mapped_blocks(std::slice::from_ref(cap));
        if i > start && bytes > remaining {
            ranges.push(start..i);
            start = i;
            remaining = limit;
        }
        remaining = remaining.saturating_sub(bytes);
    }
    if start < caps.len() {
        ranges.push(start..caps.len());
    }
    ranges
}

pub(crate) trait HostSpec: Sized + Send + Sync + 'static {
    /// Returns the CPU layout, its tensor bytes and the matching device block size.
    fn load_host(st: &SafetensorsFile, holder: usize) -> Result<(Self, usize, usize)>;
}

pub(crate) struct CheckpointHost<T> {
    pub(crate) source: DiskSourceStamp,
    slot: Mutex<Option<Arc<HostLayout<T>>>>,
    last_use: AtomicU64,
}

pub(crate) struct HostLayout<T> {
    pub(crate) spec: T,
    host_bytes: usize,
    pub(crate) weight_bytes: usize,
}

impl<T> Drop for HostLayout<T> {
    fn drop(&mut self) {
        HostRamPool::global().note_free(self.host_bytes);
    }
}

impl<T: HostSpec> CheckpointHost<T> {
    pub(crate) fn shared(registry: &crate::HostRegistry<Self>, path: &Path) -> Result<Arc<Self>> {
        crate::shared_host_owner(registry, path, |source| Self {
            source,
            slot: Mutex::default(),
            last_use: AtomicU64::default(),
        })
    }

    pub(crate) fn acquire(&self) -> Result<Arc<HostLayout<T>>> {
        let pool = HostRamPool::global();
        let mut slot = self.slot.lock().unwrap();
        let previous = self.last_use.swap(pool.next_tick(), Ordering::Relaxed);
        if let Some(layout) = slot.as_ref() {
            return Ok(layout.clone());
        }
        self.source.verify()?;
        let st = SafetensorsFile::open(&self.source.canonical_path)?;
        let (spec, host_bytes, weight_bytes) = T::load_host(&st, self.host_holder_id())?;
        self.source.verify()?;
        pool.note_alloc(host_bytes);
        if previous != 0 {
            pool.note_reload(host_bytes);
        }
        let loaded = Arc::new(HostLayout {
            spec,
            host_bytes,
            weight_bytes,
        });
        *slot = Some(loaded.clone());
        Ok(loaded)
    }
}

impl<T: HostSpec> HostRamReclaimer for CheckpointHost<T> {
    fn host_holder_id(&self) -> usize {
        self as *const Self as usize
    }
    fn last_used_tick(&self) -> u64 {
        self.last_use.load(Ordering::Relaxed)
    }
    fn is_active_in_dma(&self) -> bool {
        false
    }
    fn registered_pinned_bytes(&self) -> usize {
        0
    }
    fn unregister_pinned_bytes(&self, _: usize) -> usize {
        0
    }
    fn can_evict_to_disk(&self) -> bool {
        true
    }
    fn held_host_bytes(&self) -> usize {
        self.slot
            .try_lock()
            .ok()
            .and_then(|s| s.as_ref().map(|v| v.host_bytes))
            .unwrap_or(0)
    }
    fn evict_host_to_disk(&self, target: usize) -> usize {
        let Ok(mut slot) = self.slot.try_lock() else {
            return 0;
        };
        let Some(layout) = slot.as_ref() else {
            return 0;
        };
        if target == 0 || layout.host_bytes == 0 || Arc::strong_count(layout) > 1 {
            return 0;
        }
        slot.take().unwrap().host_bytes
    }
}
