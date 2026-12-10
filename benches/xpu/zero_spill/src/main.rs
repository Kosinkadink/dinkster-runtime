//! BlockStreamer zero-spill evidence on the XPU HAL: external VRAM pressure from another
//! process must demote resident blocks, never let this process's buffers be evicted out of
//! VRAM, and re-promote them bit-exact once the pressure clears.
//!
//! The other process is `vram_hog` (`cc -O2 vram_hog.c -lze_loader -o vram_hog`), which fills
//! the GPU until 64 MiB stay free and holds it until its stdin closes. Run under the GPU claim:
//! `cargo run --release -- ./vram_hog > zero_spill.json`. The JSON records the streamer state,
//! this process's xe DRM fdinfo (resident bytes equal to total bytes per region means the driver
//! evicted nothing to system memory) and a bit-exact check of every resident block at each stage.
use dinkster_hal::{ComputeBackend, CudaBackend};
use dinkster_nn::BlockStreamer;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

const MIB: usize = 1 << 20;

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

/// Sums this process's xe DRM fdinfo counters (total and resident bytes per region).
fn drm_fdinfo() -> serde_json::Value {
    let mut sums: std::collections::BTreeMap<String, u64> = Default::default();
    let mut seen_clients = std::collections::BTreeSet::new();
    if let Ok(rd) = std::fs::read_dir("/proc/self/fdinfo") {
        for e in rd.flatten() {
            let Ok(txt) = std::fs::read_to_string(e.path()) else { continue };
            if !txt.contains("drm-driver:\txe") {
                continue;
            }
            let client = txt.lines().find(|l| l.starts_with("drm-client-id")).unwrap_or("").to_string();
            if !seen_clients.insert(client) {
                continue;
            }
            for l in txt.lines() {
                if let Some((k, v)) = l.split_once(':') {
                    if k.starts_with("drm-total-") || k.starts_with("drm-resident-") {
                        let mut it = v.split_whitespace();
                        let n: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        let mult = match it.next() {
                            Some("KiB") => 1024,
                            Some("MiB") => 1 << 20,
                            Some("GiB") => 1 << 30,
                            _ => 1,
                        };
                        *sums.entry(k.to_string()).or_default() += n * mult;
                    }
                }
            }
        }
    }
    serde_json::to_value(sums).unwrap()
}

fn check_blocks(be: &CudaBackend, s: &BlockStreamer, blobs: &[Vec<u8>]) -> (usize, usize) {
    let mut checked = 0;
    let mut mismatched = 0;
    for (i, want) in blobs.iter().enumerate() {
        if let Some(p) = s.resident_block_ptr(i) {
            let mut got = vec![0u8; want.len()];
            unsafe { be.d2h_copy_sync(&mut got, p).unwrap() };
            checked += 1;
            if &got != want {
                mismatched += 1;
            }
        }
    }
    (checked, mismatched)
}

fn main() -> anyhow::Result<()> {
    let hog = std::env::args().nth(1).expect("path to vram_hog");
    {
        use dinkster_hal::DeviceBackend;
        let x = dinkster_hal::xpu::XpuBackend::open(0, 1 << 30)?;
        eprintln!(
            "device={} ip_version={:#x} arch={} release={} subgroup={} total={} caps={:?}",
            x.device_name(),
            x.ip_version(),
            x.ip_version() >> 22,
            (x.ip_version() >> 14) & 0xff,
            x.subgroup_width(),
            x.total_device_bytes(),
            x.capabilities()
        );
    }
    let headroom = 256 * MIB;
    let block = 256 * MIB;
    let nblocks = 16;
    let be = CudaBackend::new(9usize << 30)?;
    let blobs: Vec<Vec<u8>> = (0..nblocks).map(|i| pattern(block, 1000 + i as u32)).collect();
    let mut s = BlockStreamer::from_arena_and_tail(&be, None, 0, 0, blobs.clone(), block, headroom)?;
    let mut log = serde_json::Map::new();
    let snap = |s: &BlockStreamer, be: &CudaBackend| {
        serde_json::json!({
            "num_resident": s.num_resident(),
            "num_blocks": s.num_blocks(),
            "allocated_bytes": be.allocated_vram_bytes(),
            "budget_bytes": be.vram_budget_bytes(),
            "free_hw_bytes": be.free_hardware_vram_bytes(),
            "deficit_bytes": be.vram_pressure_deficit(headroom),
            "drm_fdinfo": drm_fdinfo(),
        })
    };
    // First park builds the host mirror that re-promotion streams back from.
    s.park_to_pinned_host()?;
    s.resume_from_pinned_host(headroom)?;
    log.insert("initial".into(), snap(&s, &be));
    let (c0, m0) = check_blocks(&be, &s, &blobs);
    log.insert("initial_check".into(), serde_json::json!({"checked": c0, "mismatched": m0}));

    let mut child = Command::new(&hog).arg("64").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let child_pid = child.id();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line)?;
    log.insert("external_process".into(), serde_json::json!({"pid": child_pid, "report": line.trim()}));
    log.insert("under_pressure_before_govern".into(), snap(&s, &be));
    let t = Instant::now();
    let changed = s.govern_wddm_spillover(headroom)?;
    log.insert("demote".into(), serde_json::json!({"blocks_changed": changed, "ms": t.elapsed().as_secs_f64() * 1e3}));
    log.insert("after_demote".into(), snap(&s, &be));
    let (c1, m1) = check_blocks(&be, &s, &blobs);
    log.insert("after_demote_check".into(), serde_json::json!({"checked": c1, "mismatched": m1}));

    drop(child.stdin.take());
    line.clear();
    out.read_line(&mut line)?;
    let status = child.wait()?;
    log.insert("external_released".into(), serde_json::json!({"report": line.trim(), "exit": status.code()}));
    let t = Instant::now();
    let changed = s.govern_wddm_spillover(headroom)?;
    log.insert("repromote".into(), serde_json::json!({"blocks_changed": changed, "ms": t.elapsed().as_secs_f64() * 1e3}));
    log.insert("after_repromote".into(), snap(&s, &be));
    let (c2, m2) = check_blocks(&be, &s, &blobs);
    log.insert("after_repromote_check".into(), serde_json::json!({"checked": c2, "mismatched": m2}));
    let mut f = std::io::stdout();
    writeln!(f, "{}", serde_json::to_string_pretty(&serde_json::Value::Object(log))?)?;
    Ok(())
}
