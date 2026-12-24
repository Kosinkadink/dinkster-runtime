//! Reclaim CPU tensors independently of the device weights in a mixed model.
use anyhow::Result;
use dinkster_hal::{CudaBackend, HostRamPool, HostRamReclaimer, HostWeightOwner};
use dinkster_nn::shared_host::DiskSourceStamp;
use dinkster_safetensors::SafetensorsFile;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Host bytes of checkpoint blocks of sizes `caps`, as the loader that packs them counts them.
pub(crate) fn mapped_blocks(caps: &[usize]) -> usize {
    dinkster_nn::shared_host::SharedHostWeights::host_bytes_of(caps)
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
    admission_holds: AtomicUsize,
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
            admission_holds: AtomicUsize::new(0),
        })
    }

    pub(crate) fn acquire(&self) -> Result<Arc<HostLayout<T>>> {
        self.acquire_with(None)
    }

    /// `acquire` for a caller that has the checkpoint open as `st`.
    pub(crate) fn acquire_from(&self, st: &SafetensorsFile) -> Result<Arc<HostLayout<T>>> {
        self.acquire_with(Some(st))
    }

    fn acquire_with(&self, open: Option<&SafetensorsFile>) -> Result<Arc<HostLayout<T>>> {
        let pool = HostRamPool::global();
        let mut slot = self.slot.lock().unwrap();
        let previous = self.last_use.swap(pool.next_tick(), Ordering::Relaxed);
        if let Some(layout) = slot.as_ref() {
            return Ok(layout.clone());
        }
        self.source.verify()?;
        let reopened;
        let st = match open {
            Some(st) => st,
            None => {
                reopened = SafetensorsFile::open(&self.source.canonical_path)?;
                &reopened
            }
        };
        let (spec, host_bytes, weight_bytes) = T::load_host(st, self.host_holder_id())?;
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

/// A call that counts on the layout being on the host holds it there until it is released.
impl<T: HostSpec> HostWeightOwner for CheckpointHost<T> {
    fn admission_holds(&self) -> &AtomicUsize {
        &self.admission_holds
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
        if target == 0
            || layout.host_bytes == 0
            || Arc::strong_count(layout) > 1
            || self.admission_holds.load(Ordering::Acquire) != 0
        {
            return 0;
        }
        slot.take().unwrap().host_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_hal::HostWeightHold;

    struct Table;

    impl HostSpec for Table {
        fn load_host(_: &SafetensorsFile, _: usize) -> Result<(Self, usize, usize)> {
            Ok((Self, 4096, 0))
        }
    }

    #[test]
    fn a_layout_a_call_counts_on_stays_on_the_host_until_the_call_releases_it() {
        // The layout's bytes are counted in the process's host pool.
        let _device = dinkster_hal::device_test_guard();
        let name = format!("held-layout-{}.safetensors", std::process::id());
        let path = std::env::temp_dir().join(name);
        // A checkpoint with no tensors: the length of its header, and the header.
        std::fs::write(&path, [&8u64.to_le_bytes()[..], b"{}      "].concat()).unwrap();
        static HOSTS: crate::HostRegistry<CheckpointHost<Table>> = std::sync::OnceLock::new();
        let host = CheckpointHost::shared(&HOSTS, &path).unwrap();
        drop(host.acquire().unwrap());
        let owner: Arc<dyn HostWeightOwner> = host.clone();
        let mut hold = HostWeightHold::default();
        assert_eq!(hold.protect(&owner), 4096);
        assert_eq!(host.evict_host_to_disk(usize::MAX), 0);
        drop(hold);
        assert_eq!(host.evict_host_to_disk(usize::MAX), 4096);
        std::fs::remove_file(path).unwrap();
    }
}
