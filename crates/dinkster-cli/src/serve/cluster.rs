//! Concurrent Multi-Workflow & Multi-GPU Daemon Cluster Scheduler and Socket Server.

use super::*;

#[derive(Clone, Debug)]
struct DeviceSlotMeta {
    busy: bool,
    hot_digests: BTreeSet<String>,
    parked_digests: BTreeSet<String>,
    free_budget_bytes: usize,
}

/// Concurrent Multi-Workflow & Multi-GPU Daemon Cluster (`DaemonCluster`):
/// - Concurrent multi-connection `DKSV` socket dispatch (`1` OS thread per client connection).
/// - Cache-affinity Solo (`1` GPU) & deadlock-free atomic Gang (`2..=8` GPUs) `DeviceScheduler`.
/// - Zero-silo Multi-GPU sharing: Solo and Multi-GPU Gang workflows execute directly against
///   each GPU's own `DaemonState::unified_diffusion_engines` cache (`0` duplicate VRAM).
/// - Lock-free inter-step & intra-step `CancelToken` / `CancelScope` cancellation + streaming progress frames.
struct DaemonCluster {
    started_at: Instant,
    budget_gib: f64,
    default_budget_bytes: usize,
    qwen_tokenizer_override: Option<PathBuf>,
    explicit_ordinals: Option<Vec<usize>>,
    shared_archives: Arc<SharedArchiveRegistry>,
    slots: RwLock<BTreeMap<usize, Mutex<DaemonState>>>,
    sched: (Mutex<BTreeMap<usize, DeviceSlotMeta>>, Condvar),
    active_requests: Mutex<BTreeMap<String, Arc<CancelToken>>>,
    req_seq: AtomicU64,
    shutdown_flag: AtomicBool,
}

struct ActiveRequestGuard<'c> {
    cluster: &'c DaemonCluster,
    req_id: String,
}

impl<'c> Drop for ActiveRequestGuard<'c> {
    fn drop(&mut self) {
        if let Ok(mut map) = self.cluster.active_requests.lock() {
            map.remove(&self.req_id);
            // Other processes wait for an idle server's answer to a memory request.
            dinkster_hal::ledger::set_worker_idle(map.is_empty());
        }
    }
}

struct ClusterLeaseGuard<'c> {
    cluster: &'c DaemonCluster,
    ordinals: Vec<usize>,
}

impl<'c> Drop for ClusterLeaseGuard<'c> {
    fn drop(&mut self) {
        self.cluster.release_ordinals(&self.ordinals);
    }
}

impl DaemonCluster {
    /// Lets other processes on the memory ledger, and allocations in this one, take device
    /// memory from the cards whose state no request is using.
    fn answer_memory_requests(self: &Arc<Self>) {
        let for_vram = Arc::downgrade(self);
        let for_ram = Arc::downgrade(self);
        dinkster_hal::ledger::set_worker_idle(true);
        dinkster_nn::orchestrator::register_idle_holder(dinkster_nn::orchestrator::IdleHolder {
            release_vram: Box::new(move |device, need| {
                let Some(cluster) = for_vram.upgrade() else {
                    return 0;
                };
                let Ok(slots) = cluster.slots.try_read() else {
                    return 0;
                };
                let mut freed = 0usize;
                for state in slots.values() {
                    let Ok(mut state) = state.try_lock() else {
                        continue;
                    };
                    let on_device = state.backend.as_ref().is_some_and(|be| {
                        dinkster_hal::ledger::device_index_for(be.kind(), be.device_ordinal())
                            == Some(device)
                    });
                    if on_device && freed < need {
                        freed += state.release_vram_for_request(need - freed);
                    }
                }
                freed
            }),
            release_host_ram: Box::new(move || {
                let Some(cluster) = for_ram.upgrade() else {
                    return 0;
                };
                let Ok(slots) = cluster.slots.try_read() else {
                    return 0;
                };
                let mut freed = 0usize;
                for state in slots.values() {
                    if let Ok(mut state) = state.try_lock() {
                        freed += state.evict_parked_host_copies();
                    }
                }
                freed
            }),
        });
    }

    fn new(
        budget_gib: f64,
        qwen_tokenizer_override: Option<PathBuf>,
        explicit_ordinals: Option<Vec<usize>>,
    ) -> Self {
        let default_budget_bytes = (budget_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
        let shared_archives = Arc::new(SharedArchiveRegistry::default());
        let mut init_slots = BTreeMap::new();
        let mut init_meta = BTreeMap::new();
        if let Some(ref ords) = explicit_ordinals {
            for &ord in ords {
                init_slots.insert(
                    ord,
                    Mutex::new(DaemonState::new_on_device(
                        ord,
                        budget_gib,
                        qwen_tokenizer_override.clone(),
                        Arc::clone(&shared_archives),
                    )),
                );
                init_meta.insert(
                    ord,
                    DeviceSlotMeta {
                        busy: false,
                        hot_digests: BTreeSet::new(),
                        parked_digests: BTreeSet::new(),
                        free_budget_bytes: default_budget_bytes,
                    },
                );
            }
        }
        Self {
            started_at: Instant::now(),
            budget_gib,
            default_budget_bytes,
            qwen_tokenizer_override,
            explicit_ordinals,
            shared_archives,
            slots: RwLock::new(init_slots),
            sched: (Mutex::new(init_meta), Condvar::new()),
            active_requests: Mutex::new(BTreeMap::new()),
            req_seq: AtomicU64::new(1),
            shutdown_flag: AtomicBool::new(false),
        }
    }

    #[inline]
    fn is_shutdown(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    fn ensure_devices_populated(&self) -> Result<()> {
        if !self.slots.read().unwrap().is_empty() {
            return Ok(());
        }
        let mut w_slots = self.slots.write().unwrap();
        if !w_slots.is_empty() {
            return Ok(());
        }
        let ords: Vec<usize> = match &self.explicit_ordinals {
            Some(v) => v.clone(),
            None => {
                let n = CudaBackend::device_count().max(1);
                (0..n).collect()
            }
        };
        let mut meta = self.sched.0.lock().unwrap();
        for ord in ords {
            w_slots.insert(
                ord,
                Mutex::new(DaemonState::new_on_device(
                    ord,
                    self.budget_gib,
                    self.qwen_tokenizer_override.clone(),
                    Arc::clone(&self.shared_archives),
                )),
            );
            meta.insert(
                ord,
                DeviceSlotMeta {
                    busy: false,
                    hot_digests: BTreeSet::new(),
                    parked_digests: BTreeSet::new(),
                    free_budget_bytes: self.default_budget_bytes,
                },
            );
        }
        Ok(())
    }

    fn eager_init_all(&self) -> Result<()> {
        self.ensure_devices_populated()?;
        let r_slots = self.slots.read().unwrap();
        for slot_mtx in r_slots.values() {
            let mut st = slot_mtx.lock().unwrap();
            let _ = st.ensure_backend()?;
        }
        Ok(())
    }

    fn register_request(&self, req: &Value) -> (String, Arc<CancelToken>, ActiveRequestGuard<'_>) {
        let req_id = req
            .get("request_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let seq = self.req_seq.fetch_add(1, Ordering::Relaxed);
                format!("req-{seq}")
            });
        let tok = CancelToken::new();
        self.active_requests
            .lock()
            .unwrap()
            .insert(req_id.clone(), Arc::clone(&tok));
        dinkster_hal::ledger::set_worker_idle(false);
        (
            req_id.clone(),
            tok,
            ActiveRequestGuard {
                cluster: self,
                req_id,
            },
        )
    }

    fn score_device_affinity(meta: &DeviceSlotMeta, target_digest: Option<&str>) -> u128 {
        let mut score = meta.free_budget_bytes as u128;
        if let Some(dig) = target_digest {
            if meta.hot_digests.contains(dig) {
                score += 1_000_000_000_000u128;
            } else if meta.parked_digests.contains(dig) {
                score += 500_000_000_000u128;
            }
        }
        score
    }

    fn acquire_solo(
        &self,
        preferred_device: Option<usize>,
        target_digest: Option<&str>,
    ) -> Result<ClusterLeaseGuard<'_>> {
        self.ensure_devices_populated()?;
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        if let Some(ord) = preferred_device {
            if !meta_map.contains_key(&ord) {
                bail!(
                    "Requested device ordinal {ord} is not in allowed daemon devices {:?}",
                    meta_map.keys().collect::<Vec<_>>()
                );
            }
        }
        loop {
            if self.is_shutdown() {
                bail!("Daemon is shutting down");
            }
            if let Some(ord) = preferred_device {
                let entry = meta_map.get_mut(&ord).unwrap();
                if !entry.busy {
                    entry.busy = true;
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: vec![ord],
                    });
                }
            } else {
                let best = meta_map
                    .iter()
                    .filter(|(_, m)| !m.busy)
                    .max_by_key(|(_, m)| Self::score_device_affinity(m, target_digest))
                    .map(|(&ord, _)| ord);
                if let Some(ord) = best {
                    meta_map.get_mut(&ord).unwrap().busy = true;
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: vec![ord],
                    });
                }
            }
            meta_map = cv.wait(meta_map).unwrap();
        }
    }

    fn acquire_gang(
        &self,
        explicit_ordinals: Option<&[usize]>,
        num_gpus: usize,
        target_digest: Option<&str>,
    ) -> Result<ClusterLeaseGuard<'_>> {
        self.ensure_devices_populated()?;
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        let req_ords: Option<Vec<usize>> = if let Some(ords) = explicit_ordinals {
            let mut sorted = ords.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.is_empty() {
                bail!("Empty 'device_ordinals' array");
            }
            for &o in &sorted {
                if !meta_map.contains_key(&o) {
                    bail!(
                        "Requested gang device ordinal {o} is not in allowed daemon devices {:?}",
                        meta_map.keys().collect::<Vec<_>>()
                    );
                }
            }
            Some(sorted)
        } else {
            if num_gpus > meta_map.len() {
                bail!(
                    "Requested num_gpus={num_gpus}, but daemon only has {} allowed GPU(s) {:?}",
                    meta_map.len(),
                    meta_map.keys().collect::<Vec<_>>()
                );
            }
            None
        };

        loop {
            if self.is_shutdown() {
                bail!("Daemon is shutting down");
            }
            if let Some(ref ords) = req_ords {
                if ords.iter().all(|o| !meta_map[o].busy) {
                    for &o in ords {
                        meta_map.get_mut(&o).unwrap().busy = true;
                    }
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: ords.clone(),
                    });
                }
            } else {
                let mut idle: Vec<(usize, u128)> = meta_map
                    .iter()
                    .filter(|(_, m)| !m.busy)
                    .map(|(&o, m)| (o, Self::score_device_affinity(m, target_digest)))
                    .collect();
                if idle.len() >= num_gpus {
                    idle.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut chosen: Vec<usize> =
                        idle.into_iter().take(num_gpus).map(|(o, _)| o).collect();
                    chosen.sort_unstable();
                    for &o in &chosen {
                        meta_map.get_mut(&o).unwrap().busy = true;
                    }
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: chosen,
                    });
                }
            }
            meta_map = cv.wait(meta_map).unwrap();
        }
    }

    fn acquire_all_devices(&self) -> Result<ClusterLeaseGuard<'_>> {
        if self.slots.read().unwrap().is_empty() {
            return Ok(ClusterLeaseGuard {
                cluster: self,
                ordinals: Vec::new(),
            });
        }
        let all_ords: Vec<usize> = self.slots.read().unwrap().keys().copied().collect();
        self.acquire_gang(Some(&all_ords), all_ords.len(), None)
    }

    fn release_ordinals(&self, ordinals: &[usize]) {
        if ordinals.is_empty() {
            return;
        }
        // Snapshot updated hot/parked digests & free budget on each released slot before notifying waiters:
        let mut updates = Vec::with_capacity(ordinals.len());
        {
            let r_slots = self.slots.read().unwrap();
            for &ord in ordinals {
                if let Some(slot_mtx) = r_slots.get(&ord) {
                    if let Ok(st) = slot_mtx.try_lock() {
                        updates.push((ord, st.affinity_snapshot()));
                    }
                }
            }
        }
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        for (ord, (hot, parked, free_b)) in updates {
            if let Some(m) = meta_map.get_mut(&ord) {
                m.hot_digests = hot;
                m.parked_digests = parked;
                m.free_budget_bytes = free_b;
            }
        }
        for &ord in ordinals {
            if let Some(m) = meta_map.get_mut(&ord) {
                m.busy = false;
            }
        }
        cv.notify_all();
    }

    fn cluster_status_json(&self) -> Value {
        let r_slots = self.slots.read().unwrap();
        let meta_map = self.sched.0.lock().unwrap().clone();
        let active_reqs: Vec<String> = self
            .active_requests
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();

        let mut any_cuda_init = false;
        let mut total_alloc_vmm = 0usize;
        let mut total_model_vmm = 0usize;
        let mut max_peak_vmm = 0usize;
        let mut total_hw_delta = 0usize;
        let mut total_hw_free = 0usize;
        let mut total_prefixes = 0usize;
        let mut all_stages = Vec::new();
        let mut devices_arr = Vec::new();

        for (&ord, slot_mtx) in r_slots.iter() {
            let busy = meta_map.get(&ord).map(|m| m.busy).unwrap_or(false);
            if let Ok(st) = slot_mtx.try_lock() {
                let sj = st.status_json();
                let ci = sj["cuda_initialized"].as_bool().unwrap_or(false);
                any_cuda_init |= ci;
                total_alloc_vmm += sj["allocated_vmm_bytes"].as_u64().unwrap_or(0) as usize;
                total_model_vmm += sj["model_allocated_vmm_bytes"].as_u64().unwrap_or(0) as usize;
                max_peak_vmm =
                    max_peak_vmm.max(sj["peak_vmm_bytes"].as_u64().unwrap_or(0) as usize);
                total_hw_delta += sj["hardware_vram_delta_bytes"].as_u64().unwrap_or(0) as usize;
                total_hw_free += sj["free_hardware_vram_bytes"].as_u64().unwrap_or(0) as usize;
                total_prefixes +=
                    sj["qwen3vl_prefix_cache_entries"].as_u64().unwrap_or(0) as usize;
                if let Some(arr) = sj["stages"].as_array() {
                    for item in arr {
                        let mut tagged = item.clone();
                        if let Some(obj) = tagged.as_object_mut() {
                            obj.insert("device_ordinal".to_string(), json!(ord));
                        }
                        all_stages.push(tagged);
                    }
                }
                devices_arr.push(json!({
                    "device_ordinal": ord,
                    "busy": busy,
                    "status": sj,
                }));
            } else {
                let m = meta_map.get(&ord);
                devices_arr.push(json!({
                    "device_ordinal": ord,
                    "busy": true,
                    "hot_digests": m.map(|x| &x.hot_digests),
                    "parked_digests": m.map(|x| &x.parked_digests),
                }));
            }
        }

        let host_ram = dinkster_hal::query_host_ram_info();
        let max_nonlocal_spill = devices_arr
            .iter()
            .filter_map(|d| d["status"]["wddm_and_host_memory"]["nonlocal_spill_bytes"].as_u64())
            .max()
            .unwrap_or(0);
        let wddm_mode_str = devices_arr
            .iter()
            .filter_map(|d| d["status"]["wddm_and_host_memory"]["wddm_mode"].as_str())
            .find(|&m| m != "none")
            .unwrap_or("none");

        json!({
            "ok": true,
            "protocol_version": DKSV_VERSION,
            "wire_abi_version": DKSV_VERSION,
            "runtime_version": DK_RUNTIME_VERSION,
            "git_sha": DK_GIT_SHA,
            "pid": std::process::id(),
            "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
            "cuda_initialized": any_cuda_init,
            "budget_bytes": self.default_budget_bytes,
            "allocated_vmm_bytes": total_alloc_vmm,
            "model_allocated_vmm_bytes": total_model_vmm,
            "peak_vmm_bytes": max_peak_vmm,
            "hardware_vram_delta_bytes": total_hw_delta,
            "free_hardware_vram_bytes": total_hw_free,
            "wddm_mode": wddm_mode_str,
            "max_nonlocal_spill_bytes": max_nonlocal_spill,
            "host_total_ram_bytes": host_ram.total_bytes,
            "host_avail_ram_bytes": host_ram.avail_bytes,
            "pinned_host_bytes": host_ram.pinned_used_bytes,
            "pinned_quota_bytes": host_ram.pinned_quota_bytes,
            "shared_archive_mmaps": self.shared_archives.len(),
            "active_requests": active_reqs,
            "cached_stage_count": all_stages.len(),
            "qwen3vl_prefix_cache_entries": total_prefixes,
            "stages": all_stages,
            "devices": devices_arr,
        })
    }

    fn handle_cluster_request<W: Write + Send>(
        &self,
        req: &Value,
        payload_bytes: &[u8],
        stream_writer: &Mutex<&mut W>,
    ) -> Result<(Value, PayloadBuilder, bool)> {
        let t_req = Instant::now();
        let op = req
            .get("op")
            .and_then(|v| v.as_str())
            .context("Missing 'op' string in DKSV request header")?;
        let mut resp_payload = PayloadBuilder::new();

        match op {
            "ping" | "hello" | "health" => {
                let any_cuda = self
                    .slots
                    .read()
                    .unwrap()
                    .values()
                    .any(|m| m.try_lock().map(|s| s.backend.is_some()).unwrap_or(true));
                let hdr = json!({
                    "ok": true,
                    "op": op,
                    "protocol_version": DKSV_VERSION,
                    "wire_abi_version": DKSV_VERSION,
                    "runtime_version": DK_RUNTIME_VERSION,
                    "git_sha": DK_GIT_SHA,
                    "pid": std::process::id(),
                    "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
                    "cuda_initialized": any_cuda,
                });
                return Ok((hdr, resp_payload, false));
            }
            "status" => return Ok((self.cluster_status_json(), resp_payload, false)),
            "cancel" => {
                let cancel_all = req
                    .get("cancel_all")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let map = self.active_requests.lock().unwrap();
                let mut cancelled_ids = Vec::new();
                if cancel_all {
                    for (id, tok) in map.iter() {
                        tok.cancel();
                        cancelled_ids.push(id.clone());
                    }
                } else if let Some(target_id) = req.get("request_id").and_then(|v| v.as_str()) {
                    if let Some(tok) = map.get(target_id) {
                        tok.cancel();
                        cancelled_ids.push(target_id.to_string());
                    }
                } else {
                    bail!("op='cancel' requires 'request_id' string or 'cancel_all': true");
                }
                return Ok((
                    json!({
                        "ok": true,
                        "op": "cancel",
                        "cancelled_found": !cancelled_ids.is_empty(),
                        "cancelled_request_ids": cancelled_ids,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "trim_host_cache" => {
                let trimmed = self.shared_archives.clear();
                return Ok((
                    json!({
                        "ok": true,
                        "op": "trim_host_cache",
                        "trimmed_archive_mmaps": trimmed,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "park_all" | "park_models" => {
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => self.acquire_all_devices()?,
                };
                let mut freed = 0usize;
                let mut alloc = 0usize;
                let mut model_alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        freed += st.park_all()?;
                        alloc += st.allocated_vmm_bytes();
                        model_alloc += st.model_vmm_bytes();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": op,
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "model_allocated_vmm_bytes": model_alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "evict" | "unload_models" => {
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let filter_dig = req.get("asset_digest").and_then(|v| v.as_str());
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => self.acquire_all_devices()?,
                };
                let mut unloaded_count = 0usize;
                let mut alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        unloaded_count += st.unload_matching(filter_dig);
                        alloc += st.allocated_vmm_bytes();
                    }
                }
                if target_dev.is_none() {
                    if let Some(dig) = filter_dig {
                        self.shared_archives.remove(dig);
                    } else {
                        self.shared_archives.clear();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": op,
                        "unloaded_stages": unloaded_count,
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "set_vram_budget" => {
                let new_gib = req
                    .get("budget_gib")
                    .and_then(|v| v.as_f64())
                    .context("op='set_vram_budget' requires numeric 'budget_gib'")?;
                let new_bytes = (new_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => {
                        self.ensure_devices_populated()?;
                        self.acquire_all_devices()?
                    }
                };
                let mut freed = 0usize;
                let mut alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        freed += st.set_soft_budget_bytes(new_bytes)?;
                        alloc += st.allocated_vmm_bytes();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": "set_vram_budget",
                        "soft_budget_bytes": new_bytes,
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "shutdown" => {
                {
                    let map = self.active_requests.lock().unwrap();
                    for tok in map.values() {
                        tok.cancel();
                    }
                }
                let lease = self.acquire_all_devices()?;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        let _ = st.park_all();
                        st.evict_all();
                    }
                }
                self.shared_archives.clear();
                self.shutdown_flag.store(true, Ordering::Release);
                self.sched.1.notify_all();
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": "shutdown",
                    }),
                    resp_payload,
                    true,
                ));
            }
            _ => {}
        }

        let tensor_descs: Vec<WireTensorDesc> = match req.get("tensors") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .context("Invalid 'tensors' descriptor array in request header")?,
            _ => Vec::new(),
        };
        let pview = PayloadView::new(&tensor_descs, payload_bytes)?;
        let (req_id, cancel_token, _req_guard) = self.register_request(req);

        let preferred_device = req
            .get("device")
            .or_else(|| req.get("device_ordinal"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let target_digest_opt = req
            .get("ckpt_path")
            .and_then(|v| v.as_str())
            .and_then(|p| compute_asset_digest(Path::new(p)).ok().map(|(_, d)| d));

        if op == "diffusion_sample" {
            let hdr = self.handle_cluster_diffusion_sample(
                req,
                &pview,
                &mut resp_payload,
                t_req,
                &req_id,
                &cancel_token,
                preferred_device,
                stream_writer,
            )?;
            return Ok((hdr, resp_payload, false));
        }

        // Single-GPU stage ops (`encode_text`, `encode_vision`, `forward_diffusion`, `diffusion_step`, `vae_decode`, `vae_encode`, `pipeline_prompt_to_image`):
        let lease = self.acquire_solo(preferred_device, target_digest_opt.as_deref())?;
        let ord = lease.ordinals[0];
        let mut hdr = {
            let r_slots = self.slots.read().unwrap();
            let mut st = r_slots[&ord].lock().unwrap();
            let be = st.ensure_backend()?;
            let _cancel_scope = CancelScope::bind(&cancel_token, &[be]);
            let (h, pb, _) = st.handle_request(req, payload_bytes)?;
            resp_payload = pb;
            h
        };
        if let Some(obj) = hdr.as_object_mut() {
            obj.insert("device_ordinal".to_string(), json!(ord));
            obj.insert("request_id".to_string(), json!(req_id));
        }
        Ok((hdr, resp_payload, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_cluster_diffusion_sample<W: Write + Send>(
        &self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
        req_id: &str,
        cancel_token: &Arc<CancelToken>,
        preferred_device: Option<usize>,
        stream_writer: &Mutex<&mut W>,
    ) -> Result<Value> {
        let (canon, digest) = DaemonState::resolve_ckpt(req, "ckpt_path")?;
        let explicit_ords: Option<Vec<usize>> = if let Some(arr) = req
            .get("device_ordinals")
            .or_else(|| req.get("devices"))
            .and_then(|v| v.as_array())
        {
            let mut ords = Vec::with_capacity(arr.len());
            for item in arr {
                ords.push(
                    item.as_u64()
                        .context("Non-integer entry in 'device_ordinals'")?
                        as usize,
                );
            }
            Some(ords)
        } else {
            None
        };
        let num_gpus = explicit_ords
            .as_ref()
            .map(|o| o.len())
            .unwrap_or_else(|| {
                req.get("num_gpus")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize
            })
            .max(1);

        let stream_progress = req
            .get("stream_progress")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let req_id_owned = req_id.to_string();
        let progress_fn = |ev: SamplerProgressEvent| -> Result<()> {
            if stream_progress {
                let empty = PayloadBuilder::new();
                let frame_hdr = json!({
                    "ok": true,
                    "event": "progress",
                    "request_id": req_id_owned,
                    "step": ev.step_idx + 1,
                    "total_steps": ev.total_steps,
                    "sigma": ev.sigma,
                    "sigma_next": ev.sigma_next,
                    "percent": ev.percent,
                    "step_ms": ev.step_elapsed_s * 1000.0,
                });
                let mut w = stream_writer.lock().unwrap();
                write_wire_frame(*w, frame_hdr, &empty)?;
                w.flush()?;
            }
            Ok(())
        };
        let progress_cb_opt: Option<&(dyn Fn(SamplerProgressEvent) -> Result<()> + Send + Sync)> =
            if stream_progress {
                Some(&progress_fn)
            } else {
                None
            };

        if num_gpus == 1 && explicit_ords.as_ref().map(|v| v.len() <= 1).unwrap_or(true) {
            let pref = explicit_ords
                .as_ref()
                .and_then(|v| v.first().copied())
                .or(preferred_device);
            let lease = self.acquire_solo(pref, Some(&digest))?;
            let ord = lease.ordinals[0];
            let r_slots = self.slots.read().unwrap();
            let mut st = r_slots[&ord].lock().unwrap();
            let be = st.ensure_backend()?;
            let _cancel_scope = CancelScope::bind(cancel_token, &[be]);
            let mut hdr = st.handle_diffusion_sample_with_hooks(
                req,
                pview,
                resp_payload,
                t_req,
                Some(cancel_token.flag()),
                progress_cb_opt,
            )?;
            if let Some(obj) = hdr.as_object_mut() {
                obj.insert("request_id".to_string(), json!(req_id));
            }
            return Ok(hdr);
        }

        // Zero-Silo Multi-GPU Gang Lease (`2..=8` GPUs): drives each leased GPU's own `DaemonState`
        // `unified_diffusion_engines[digest]` in parallel via `sample_diffusion_gang_borrowed_f32`.
        let lease = self.acquire_gang(explicit_ords.as_deref(), num_gpus, Some(&digest))?;
        let leased_ords = lease.ordinals.clone();
        let r_slots = self.slots.read().unwrap();

        // Lock leased slots in strictly ascending ordinal order (deadlock-free):
        let mut guards = Vec::with_capacity(leased_ords.len());
        for &ord in &leased_ords {
            guards.push(r_slots[&ord].lock().unwrap());
        }

        let mut backends = Vec::with_capacity(guards.len());
        for g in guards.iter_mut() {
            backends.push(g.ensure_backend()?);
        }
        let _cancel_scope = CancelScope::bind(cancel_token, &backends);

        // Pre-open shared mmap archive ONCE across all gang GPUs, then load/resume all ranks in parallel!
        let _ = self.shared_archives.open_or_get(&canon, &digest)?;
        let load_stats: Vec<(bool, usize)> = {
            let state_refs: Vec<&mut DaemonState> =
                guards.iter_mut().map(|g| &mut **g).collect();
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(state_refs.len());
                let canon_ref = canon.as_path();
                let dig_ref = digest.as_str();
                for st in state_refs {
                    handles.push(
                        s.spawn(move || st.ensure_unified_diffusion_loaded(canon_ref, dig_ref)),
                    );
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("Gang rank load thread panicked"))??,
                    );
                }
                Ok::<_, anyhow::Error>(out)
            })?
        };
        let all_cache_hit = load_stats.iter().all(|(hit, _)| *hit);
        let total_freed: usize = load_stats.iter().map(|(_, f)| *f).sum();

        let be0 = Arc::clone(&backends[0]);
        be0.bind_thread();
        let mut ipc_scope = CudaIpcScope::new(&be0);

        let pos_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be0,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_sample")?;
        let neg_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be0,
            &mut ipc_scope,
            "neg_context",
            "neg_pooled",
        )?;

        let sigmas = resolve_request_sigmas(req, pview, &be0, &mut ipc_scope)?;
        let seed_mode = parse_request_seed_mode(req)?;
        let req_seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
        let batch_inds = parse_request_batch_inds(req);

        let (x_dims, mut init_x) = if pview.find_desc("x").is_some() {
            pview.require_f32_or_ipc("x", Some((&be0, &mut ipc_scope)))?
        } else if pview.find_desc("latent").is_some() {
            pview.require_f32_or_ipc("latent", Some((&be0, &mut ipc_scope)))?
        } else if let Some(sh_arr) = req.get("shape").and_then(|v| v.as_array()) {
            let mut sh = Vec::with_capacity(sh_arr.len());
            for item in sh_arr {
                sh.push(
                    item.as_u64()
                        .context("Non-integer dimension in header 'shape'")?
                        as usize,
                );
            }
            let n = prepare_seed_noise_f32(&sh, req_seed, seed_mode, batch_inds.as_deref())?;
            let s0 = sigmas.first().copied().unwrap_or(1.0);
            (sh, n.into_iter().map(|v| v * s0).collect())
        } else {
            bail!("diffusion_sample requires 'x'/'latent' tensor or header 'shape' + 'seed'");
        };
        if req
            .get("add_noise")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && (pview.find_desc("x").is_some() || pview.find_desc("latent").is_some())
        {
            let n = prepare_seed_noise_f32(&x_dims, req_seed, seed_mode, batch_inds.as_deref())?;
            let s0 = sigmas.first().copied().unwrap_or(1.0);
            for (dst, nv) in init_x.iter_mut().zip(n.iter()) {
                *dst += *nv * s0;
            }
        }
        let input_rank = x_dims.len();
        let input_was_5d = input_rank == 5;
        let shape = DiffusionTensorShape::from_dims(&x_dims)?;

        let (aud_shape_opt, init_aud) = if pview.find_desc("audio_x").is_some() {
            let (sh, vec) = pview.require_f32_or_ipc("audio_x", Some((&be0, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else if pview.find_desc("audio_latent").is_some() {
            let (sh, vec) =
                pview.require_f32_or_ipc("audio_latent", Some((&be0, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else {
            (None, Vec::new())
        };
        let aud_t = parse_secondary_aud_t(req, aud_shape_opt.as_deref());

        let sampler_str = req
            .get("sampler")
            .and_then(|v| v.as_str())
            .unwrap_or("euler");
        let sampler = parse_sampler_kind_str(sampler_str)?;
        let attn_opts = parse_request_attention_options(req)?;
        let (step_cache_opt, cache_shift_override) = parse_request_step_cache(req)?;
        let cfg_scale = req
            .get("cfg")
            .or_else(|| req.get("cfg_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let guidance_ext = parse_request_guidance_ext(req)?;
        let mgpu_mode = parse_mgpu_mode_str(
            req.get("mgpu_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("auto"),
        )?;
        let window_layers = if let Some(wl) = req.get("window_layers") {
            parse_window_layers_json(wl)?
        } else {
            Vec::new()
        };
        let sde_opt = parse_request_sde_options(req, sampler_str);
        let dm_opt = pview
            .optional_f32_or_ipc("denoise_mask", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let adm_opt = pview
            .optional_f32_or_ipc("audio_denoise_mask", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let orig_clean_opt = pview
            .optional_f32_or_ipc("orig_clean_latent", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let diff_softness = req
            .get("differential_diffusion_softness")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let parsed_hooks = match req.get("adapter_hooks") {
            Some(hv) => Some(parse_adapter_hooks_json(hv)?),
            None => None,
        };
        let parsed_control_slots = match req.get("control_slots") {
            Some(cs_val) => Some(parse_control_slots_from_request(
                cs_val,
                pview,
                &be0,
                &mut ipc_scope,
            )?),
            None => None,
        };
        let clear_cs = req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let persist_attachments = req
            .get("persist_attachments")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let had_req_hooks = parsed_hooks.is_some();
        let had_req_slots = parsed_control_slots.is_some();

        let t_exec = Instant::now();
        let (fam, out_c, sample_res) = {
            let mut borrowed: Vec<&mut dyn DiffusionModel> = Vec::with_capacity(guards.len());
            for g in guards.iter_mut() {
                let st = g.unified_diffusion_engines.get_mut(&digest).unwrap();
                st.engine.backend().bind_thread();
                if let Some(ref hooks) = parsed_hooks {
                    if hooks.is_empty() {
                        st.engine.clear_adapter_hooks();
                    } else {
                        st.engine.attach_adapter_hooks(hooks.clone())?;
                    }
                }
                if clear_cs {
                    st.engine.clear_control_slots();
                }
                if let Some(ref slots) = parsed_control_slots {
                    if slots.is_empty() {
                        st.engine.clear_control_slots();
                    } else {
                        st.engine.attach_control_slots(slots.clone())?;
                    }
                }
                borrowed.push(st.engine.as_mut());
            }
            let fam = borrowed[0].family_kind();
            let diff_cfg = (diff_softness.is_some() || orig_clean_opt.is_some()).then(|| {
                DifferentialDiffusionConfig {
                    softness: diff_softness.unwrap_or(0.0),
                    orig_clean_primary: orig_clean_opt.as_deref(),
                    orig_clean_secondary: None,
                }
            });
            let guider = CFGGuider {
                cfg_scale,
                secondary_cfg_scale: guidance_ext.secondary_cfg_scale,
                cfg_rescale: guidance_ext.cfg_rescale,
                slg: guidance_ext.slg,
                pag_or_stg: guidance_ext.pag_or_stg,
                modality_guidance: guidance_ext.modality_guidance,
                seed_mode,
                sampler,
                attention_policy: attn_opts.policy,
                attention_options: Some(attn_opts),
                step_cache: step_cache_opt,
                cache_shift_hint: cache_shift_override.unwrap_or(1.0),
                denoise_mask: dm_opt.as_deref(),
                secondary_denoise_mask: adm_opt.as_deref(),
                sde: sde_opt,
                differential_diffusion: diff_cfg,
                cancel_flag: Some(cancel_token.flag()),
                progress_cb: progress_cb_opt,
                ..Default::default()
            };
            let outcome = sample_diffusion_gang_borrowed_f32(
                &mut borrowed,
                mgpu_mode,
                &guider,
                init_x,
                init_aud,
                shape,
                aud_t,
                &sigmas,
                &pos_cond,
                neg_cond.as_ref(),
                &window_layers,
            );
            if !persist_attachments {
                for r in borrowed.iter_mut() {
                    r.backend().bind_thread();
                    if had_req_hooks {
                        r.clear_adapter_hooks();
                    }
                    if had_req_slots {
                        r.clear_control_slots();
                    }
                }
            }
        let out_c = borrowed[0].out_channels();
            (fam, out_c, outcome?)
        };
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        be0.bind_thread();
        let out_shape = DiffusionTensorShape { c: out_c, ..shape };
        let out_dims = out_shape.to_vec_dims_ranked(input_rank);
        let mut zero_copy_out = false;
        if let Some(odesc) = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some())
        {
            let raw_out = encode_f32_to_wire_bytes(&sample_res.final_video_latent, &odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                be0.h2d_copy_sync(out_ptr, &raw_out)?;
            }
            zero_copy_out = true;
        } else {
            let stream_tag = if fam.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "latent",
                stream_tag,
                out_dims.clone(),
                &sample_res.final_video_latent,
            );
        }
        if !sample_res.final_audio_latent.is_empty() {
            let out_aud_shape = aud_shape_opt.unwrap_or_else(|| {
                if fam == DiffusionFamilyKind::MiniMaxH3 {
                    vec![1, 32, 2, aud_t.max(1)]
                } else {
                    vec![1, 8, aud_t.max(1), 16]
                }
            });
            resp_payload.push_f32(
                "audio_latent",
                "comfy.LATENT.audio",
                out_aud_shape,
                &sample_res.final_audio_latent,
            );
        }
        drop(ipc_scope);
        let total_vmm: usize = backends.iter().map(|b| b.allocated_vram_bytes()).sum();

        Ok(json!({
            "ok": true,
            "op": "diffusion_sample",
            "request_id": req_id,
            "family": fam.as_str(),
            "attention_policy": attn_opts.policy.as_str(),
            "seed_mode": seed_mode.as_str(),
            "asset_digest": digest,
            "devices_used": leased_ords,
            "num_gpus": leased_ords.len(),
            "steps": sigmas.len().saturating_sub(1),
            "cache_stats": step_cache_stats_to_json(sample_res.cache_stats.as_ref()),
            "engine_cache_hit": all_cache_hit,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "output_shape": out_dims,
            "parked_other_bytes": total_freed,
            "allocated_vmm_bytes": total_vmm,
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

#[allow(dead_code)]
fn serve_stream<S: Read + Write>(mut stream: S, state: &mut DaemonState) -> Result<bool> {
    while let Some((req_hdr, req_payload)) = read_wire_frame(&mut stream)? {
        match state.handle_request(&req_hdr, &req_payload) {
            Ok((resp_hdr, resp_payload, should_shutdown)) => {
                write_wire_frame(&mut stream, resp_hdr, &resp_payload)?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let cancelled = is_cancelled_error(&err);
                let err_hdr = json!({
                    "ok": false,
                    "cancelled": cancelled,
                    "error": format!("{err:#}"),
                });
                let empty = PayloadBuilder::new();
                write_wire_frame(&mut stream, err_hdr, &empty)?;
            }
        }
    }
    Ok(false)
}

fn serve_stream_cluster<S: Read + Write + Send>(
    mut stream: S,
    cluster: &DaemonCluster,
) -> Result<bool> {
    loop {
        if cluster.is_shutdown() {
            return Ok(true);
        }
        let Some((req_hdr, req_payload)) = read_wire_frame(&mut stream)? else {
            break;
        };
        let req_id_echo = req_hdr
            .get("request_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let outcome = {
            let writer_mtx = Mutex::new(&mut stream);
            cluster.handle_cluster_request(&req_hdr, &req_payload, &writer_mtx)
        };
        match outcome {
            Ok((resp_hdr, resp_payload, should_shutdown)) => {
                write_wire_frame(&mut stream, resp_hdr, &resp_payload)?;
                stream.flush()?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let cancelled = is_cancelled_error(&err);
                let err_hdr = json!({
                    "ok": false,
                    "cancelled": cancelled,
                    "request_id": req_id_echo,
                    "error": format!("{err:#}"),
                });
                let empty = PayloadBuilder::new();
                write_wire_frame(&mut stream, err_hdr, &empty)?;
                stream.flush()?;
            }
        }
    }
    Ok(false)
}

fn write_ready_file_atomic(ready_file: &Path, endpoint: &str) -> Result<()> {
    if let Some(parent) = ready_file.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = ready_file.with_extension(format!("tmp.{}", std::process::id()));
    let body = serde_json::to_vec_pretty(&json!({
        "ok": true,
        "endpoint": endpoint,
        "protocol_version": DKSV_VERSION,
        "wire_abi_version": DKSV_VERSION,
        "runtime_version": DK_RUNTIME_VERSION,
        "git_sha": DK_GIT_SHA,
        "pid": std::process::id(),
    }))?;
    std::fs::write(&tmp, &body)?;
    std::fs::rename(&tmp, ready_file)?;
    Ok(())
}

pub fn run_serve(args: &ServeArgs) -> Result<()> {
    if args.unix_socket.is_none() && args.bind.is_none() {
        bail!("dinkster-cli serve requires either --unix-socket <PATH> or --bind <HOST:PORT>");
    }
    if args.unix_socket.is_some() && args.bind.is_some() {
        bail!("Specify either --unix-socket or --bind, not both");
    }

    let explicit_ords = parse_devices_arg(args.devices.as_deref())?;
    let cluster = Arc::new(DaemonCluster::new(
        args.budget_gib,
        args.qwen_tokenizer_override_path(),
        explicit_ords,
    ));
    if args.eager_cuda_init {
        cluster.eager_init_all()?;
    }
    cluster.answer_memory_requests();

    if let Some(ref sock_path) = args.unix_socket {
        #[cfg(not(unix))]
        {
            let _ = sock_path;
            bail!("--unix-socket is only supported on Unix platforms; use --bind 127.0.0.1:<PORT> on Windows");
        }
        #[cfg(unix)]
        {
            if sock_path.exists() {
                let _ = std::fs::remove_file(sock_path);
            }
            if let Some(parent) = sock_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let listener = UnixListener::bind(sock_path)
                .with_context(|| format!("Failed to bind Unix socket {}", sock_path.display()))?;
            let endpoint = format!("unix://{}", sock_path.display());
            if let Some(ref rf) = args.ready_file {
                write_ready_file_atomic(rf, &endpoint)?;
            }
            println!(
                "[dinkster-serve] Ready on {endpoint} (per-GPU budget={:.2} GiB, multi-workflow cluster)",
                args.budget_gib
            );
            let _ = std::io::stdout().flush();

            let mut workers = Vec::new();
            for conn in listener.incoming() {
                if cluster.is_shutdown() {
                    break;
                }
                match conn {
                    Ok(stream) => {
                        let cl = Arc::clone(&cluster);
                        let wake_path = sock_path.clone();
                        workers.push(
                            std::thread::Builder::new()
                                .name("dksv-unix-worker".to_string())
                                .stack_size(16 << 20)
                                .spawn(move || match serve_stream_cluster(stream, &cl) {
                                    Ok(true) => {
                                        let _ = UnixStream::connect(&wake_path);
                                    }
                                    Ok(false) => {}
                                    Err(e) => {
                                        eprintln!("[dinkster-serve] Unix worker error: {e:#}");
                                    }
                                })?,
                        );
                    }
                    Err(e) => {
                        if cluster.is_shutdown() {
                            break;
                        }
                        eprintln!("[dinkster-serve] Unix accept error: {e}");
                    }
                }
            }
            for h in workers {
                let _ = h.join();
            }
            let _ = std::fs::remove_file(sock_path);
            if let Some(ref rf) = args.ready_file {
                let _ = std::fs::remove_file(rf);
            }
            return Ok(());
        }
    }

    if let Some(ref addr) = args.bind {
        let listener = TcpListener::bind(addr)
            .with_context(|| format!("Failed to bind TCP address {addr}"))?;
        let local_addr = listener.local_addr()?;
        let endpoint = format!("tcp://{local_addr}");
        if let Some(ref rf) = args.ready_file {
            write_ready_file_atomic(rf, &endpoint)?;
        }
        println!(
            "[dinkster-serve] Ready on {endpoint} (per-GPU budget={:.2} GiB, multi-workflow cluster)",
            args.budget_gib
        );
        let _ = std::io::stdout().flush();

        let mut workers = Vec::new();
        for conn in listener.incoming() {
            if cluster.is_shutdown() {
                break;
            }
            match conn {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    let cl = Arc::clone(&cluster);
                    workers.push(
                        std::thread::Builder::new()
                            .name("dksv-tcp-worker".to_string())
                            .stack_size(16 << 20)
                            .spawn(move || match serve_stream_cluster(stream, &cl) {
                                Ok(true) => {
                                    let _ = TcpStream::connect(local_addr);
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    eprintln!("[dinkster-serve] TCP worker error: {e:#}");
                                }
                            })?,
                    );
                }
                Err(e) => {
                    if cluster.is_shutdown() {
                        break;
                    }
                    eprintln!("[dinkster-serve] TCP accept error: {e}");
                }
            }
        }
        for h in workers {
            let _ = h.join();
        }
        if let Some(ref rf) = args.ready_file {
            let _ = std::fs::remove_file(rf);
        }
    }

    Ok(())
}

impl ServeArgs {
    fn qwen_tokenizer_override_path(&self) -> Option<PathBuf> {
        self.qwen_tokenizer_path.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_dksv_multistream_wire_roundtrip() {
        let mut pb = PayloadBuilder::new();
        pb.push_f32(
            "video",
            "comfy.LATENT.video",
            vec![128, 2, 4, 4],
            &vec![1.25f32; 128 * 2 * 4 * 4],
        );
        pb.push_f32(
            "audio",
            "comfy.LATENT.audio",
            vec![64, 2, 9],
            &vec![-0.5f32; 64 * 2 * 9],
        );
        pb.push_i64("tags", "comfy.CONDITIONING", vec![3], &[0, 1, 2]);

        let mut wire = Vec::new();
        write_wire_frame(
            &mut wire,
            json!({
                "op": "forward_diffusion",
                "kind": "minimax_h3",
            }),
            &pb,
        )
        .unwrap();

        let mut cur = Cursor::new(wire);
        let (hdr, raw_payload) = read_wire_frame(&mut cur).unwrap().unwrap();
        assert_eq!(hdr["op"], "forward_diffusion");
        let descs: Vec<WireTensorDesc> = serde_json::from_value(hdr["tensors"].clone()).unwrap();
        let view = PayloadView::new(&descs, &raw_payload).unwrap();

        let (vd, vb) = view.find_by_stream("comfy.LATENT.video").unwrap();
        assert_eq!(vd.shape, vec![128, 2, 4, 4]);
        let v_f32 = decode_bytes_to_f32(vd, vb).unwrap();
        assert_eq!(v_f32.len(), 128 * 2 * 4 * 4);
        assert!((v_f32[0] - 1.25).abs() < 1e-6);

        let (ad, ab) = view.find_by_stream("comfy.LATENT.audio").unwrap();
        assert_eq!(ad.shape, vec![64, 2, 9]);
        let a_f32 = decode_bytes_to_f32(ad, ab).unwrap();
        assert!((a_f32[0] + 0.5).abs() < 1e-6);

        let (t_shape, tags) = view.optional_i64("tags").unwrap().unwrap();
        assert_eq!(t_shape, vec![3]);
        assert_eq!(tags, vec![0, 1, 2]);
        assert!(read_wire_frame(&mut cur).unwrap().is_none());
    }

    #[test]
    fn test_asset_digest_detects_mutation() {
        let dir = std::env::temp_dir().join(format!("dk_digest_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("dummy.safetensors");
        std::fs::write(&fp, b"header_v1_weights_payload").unwrap();
        let (_, d1) = compute_asset_digest(&fp).unwrap();
        let (_, d1_repeat) = compute_asset_digest(&fp).unwrap();
        assert_eq!(d1, d1_repeat);

        std::fs::write(&fp, b"header_v2_weights_payload_changed").unwrap();
        let (_, d2) = compute_asset_digest(&fp).unwrap();
        assert_ne!(d1, d2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tcp_daemon_cold_ping_and_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut state = DaemonState::new(8.0, None);
            let (stream, _) = listener.accept().unwrap();
            let should_stop = serve_stream(stream, &mut state).unwrap();
            assert!(should_stop);
        });

        let mut client = std::net::TcpStream::connect(addr).unwrap();
        let empty = PayloadBuilder::new();
        write_wire_frame(&mut client, json!({ "op": "ping" }), &empty).unwrap();
        let (ping_resp, _) = read_wire_frame(&mut client).unwrap().unwrap();
        assert_eq!(ping_resp["ok"], true);
        assert_eq!(ping_resp["cuda_initialized"], false);

        write_wire_frame(&mut client, json!({ "op": "shutdown" }), &empty).unwrap();
        let (shut_resp, _) = read_wire_frame(&mut client).unwrap().unwrap();
        assert_eq!(shut_resp["ok"], true);
        handle.join().unwrap();
    }

    #[test]
    fn test_wire_tensor_desc_cuda_ipc_backwards_compat() {
        let ipc_hex = "a5".repeat(64);
        let desc = WireTensorDesc {
            name: "x".to_string(),
            stream: "comfy.LATENT".to_string(),
            dtype: "bf16".to_string(),
            shape: vec![1, 16, 64, 64],
            byte_offset: 0,
            byte_len: 0,
            cuda_ipc_handle_hex: Some(ipc_hex.clone()),
            ipc_offset_bytes: 4096,
        };
        let mut wire = Vec::new();
        let mut pb = PayloadBuilder::new();
        pb.tensors.push(desc);
        write_wire_frame(&mut wire, json!({ "op": "diffusion_step" }), &pb).unwrap();

        let mut cur = Cursor::new(wire);
        let (hdr, raw_payload) = read_wire_frame(&mut cur).unwrap().unwrap();
        assert!(raw_payload.is_empty());
        let descs: Vec<WireTensorDesc> = serde_json::from_value(hdr["tensors"].clone()).unwrap();
        let view = PayloadView::new(&descs, &raw_payload).unwrap();
        let d = view.find_desc("x").unwrap();
        assert_eq!(d.cuda_ipc_handle_hex.as_deref(), Some(ipc_hex.as_str()));
        assert_eq!(d.ipc_offset_bytes, 4096);
    }

    #[test]
    fn test_daemon_cluster_multi_device_scheduler_affinity_and_cancel() {
        // Pure CPU scheduler & control-plane test (does not initialize CUDA):
        let cluster = Arc::new(DaemonCluster::new(8.0, None, Some(vec![1, 2, 3])));
        let st_json = cluster.cluster_status_json();
        assert_eq!(st_json["cuda_initialized"], false);
        assert_eq!(st_json["devices"].as_array().unwrap().len(), 3);

        // Seed hot affinity for `"digest_h3"` on device 2 and `"digest_flux"` on device 3:
        {
            let mut meta = cluster.sched.0.lock().unwrap();
            meta.get_mut(&2)
                .unwrap()
                .hot_digests
                .insert("digest_h3".to_string());
            meta.get_mut(&3)
                .unwrap()
                .hot_digests
                .insert("digest_flux".to_string());
        }

        // 1. Solo request for `"digest_flux"` automatically routes to device 3 (hot cache affinity):
        let lease_flux = cluster.acquire_solo(None, Some("digest_flux")).unwrap();
        assert_eq!(lease_flux.ordinals, vec![3]);

        // 2. Simultaneously, a 2-GPU Gang request for `"digest_h3"` atomically acquires idle `[1, 2]`
        //    without blocking on busy device 3:
        let lease_gang = cluster.acquire_gang(None, 2, Some("digest_h3")).unwrap();
        assert_eq!(lease_gang.ordinals, vec![1, 2]);

        // 3. Register an active request ID and cancel it over the control plane while leases are held:
        let (rid, tok, _rg) = cluster.register_request(&json!({ "request_id": "wf-cancel-42" }));
        assert_eq!(rid, "wf-cancel-42");
        assert!(!tok.is_cancelled());
        let mut sink = Vec::new();
        let writer_mtx = Mutex::new(&mut sink);
        let (c_resp, _, _) = cluster
            .handle_cluster_request(
                &json!({ "op": "cancel", "request_id": "wf-cancel-42" }),
                &[],
                &writer_mtx,
            )
            .unwrap();
        assert_eq!(c_resp["ok"], true);
        assert_eq!(c_resp["cancelled_found"], true);
        assert!(tok.is_cancelled());

        // Release gang lease `[1, 2]` while `[3]` stays busy, and verify a solo request for `"digest_h3"`
        // immediately picks device 2!
        drop(lease_gang);
        {
            // Re-seed meta since DaemonState wasn't backed by CUDA in this CPU-only unit test:
            cluster
                .sched
                .0
                .lock()
                .unwrap()
                .get_mut(&2)
                .unwrap()
                .hot_digests
                .insert("digest_h3".to_string());
        }
        let lease_solo_h3 = cluster.acquire_solo(None, Some("digest_h3")).unwrap();
        assert_eq!(lease_solo_h3.ordinals, vec![2]);
        drop(lease_solo_h3);
        drop(lease_flux);
    }
}
