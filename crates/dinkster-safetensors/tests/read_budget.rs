//! Run in a separate test process because the host cap applies to every loader.
#![cfg(target_os = "linux")]

use dinkster_hal::HostRamPool;
use dinkster_safetensors::{
    direct_read_bytes, read_mapped_bytes_direct, write_raw_safetensors, OpenFileReadAhead,
    RawSafetensorEntry, SafetensorsFile,
};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

#[test]
fn checkpoint_readers_share_the_host_cap_and_release_scratch() {
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let dir = std::env::temp_dir().join(format!("read_budget_{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("weights.safetensors");
    let data: Vec<u8> = (0..(17 << 20) + 13).map(|i| (i % 251) as u8).collect();
    let shape = [data.len()];
    let entry = |name| RawSafetensorEntry {
        name,
        dtype: "U8",
        shape: &shape,
        data: &data,
    };
    write_raw_safetensors(&path, &[], &[entry("first"), entry("next")]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    file.sync_all().unwrap();
    let st = SafetensorsFile::open(&path).unwrap();
    let pool = HostRamPool::global();
    pool.set_high_ram(true);
    pool.set_explicit_cap_bytes(Some(8 << 20));
    let load = OpenFileReadAhead::start();
    let src = st.bytes("first").unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while pool.stats().held_host_bytes == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(pool.stats().held_host_bytes, 8 << 20);
    drop(load);
    assert_eq!(pool.stats().peak_held_host_bytes, 8 << 20);
    assert_eq!(pool.stats().held_host_bytes, 0);

    let mut dst = vec![0; data.len()];
    let staging = (4 << 20) + 4096;
    for cap in [staging, staging - 1] {
        pool.set_explicit_cap_bytes(Some(cap));
        pool.reset_stats();
        unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        let before = direct_read_bytes();
        dst.fill(0);
        if !read_mapped_bytes_direct(&mut dst, src) {
            dst.copy_from_slice(src);
        }
        assert!(dst == data);
        let stats = pool.stats();
        assert_eq!(stats.held_host_bytes, 0);
        assert!(stats.peak_held_host_bytes <= cap);
        // Some file systems keep every page cached even after POSIX_FADV_DONTNEED.
        if direct_read_bytes() > before {
            assert_eq!(stats.peak_held_host_bytes, staging);
        }
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
