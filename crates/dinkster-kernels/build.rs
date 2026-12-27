use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[cfg(feature = "metal")]
#[path = "metal/build_metal.rs"]
mod build_metal;

/// Builds the Metal kernel library, exporting all implemented C entry points under `dk_metal_k_*`.
/// Returns `false` off macOS, where the `metal` feature compiles without Objective-C shims.
#[cfg(feature = "metal")]
fn build_metal_kernels() -> bool {
    if !build_metal::target_is_macos() {
        return false;
    }
    let dir = Path::new("metal");
    println!("cargo:rerun-if-changed=metal");
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read metal/")
        .map(|e| e.expect("read metal/ entry").path())
        .collect();
    files.sort();
    let has_ext = |p: &PathBuf, ext: &str| p.extension().and_then(|e| e.to_str()) == Some(ext);
    // MSL is one program: shared helpers and the weight decoders come first, then every other
    // kernel file in name order.
    let first = ["common.metal", "quant.metal"];
    let mut msl: Vec<PathBuf> = first.iter().map(|f| dir.join(f)).collect();
    let rest: Vec<PathBuf> =
        files.iter().filter(|p| has_ext(p, "metal") && !msl.contains(p)).cloned().collect();
    msl.extend(rest);
    let msl_refs: Vec<&Path> = msl.iter().map(PathBuf::as_path).collect();
    build_metal::embed_msl("dk_kernels_msl.h", &[("DK_MSL_KERNELS", &msl_refs)]);
    let objc: Vec<&Path> =
        files.iter().filter(|p| has_ext(p, "m") || has_ext(p, "c")).map(PathBuf::as_path).collect();
    build_metal::compile_objc_static_with_prefix(
        "dk_kernels_metal",
        &objc,
        &[dir],
        Some(&dir.join("dk_metal_kernel_prefix.h")),
    );
    true
}

#[cfg(feature = "rocm")]
#[path = "rocm/build_hip.rs"]
mod build_hip;

fn parse_cuda_ver_dir(name: &str, prefix: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix(prefix)?;
    let mut parts = rest.split('.');
    let maj: u32 = parts.next()?.parse().ok()?;
    let min: u32 = parts
        .next()
        .and_then(|s| {
            let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
        .unwrap_or(0);
    Some((maj, min))
}

fn has_nvcc(p: &Path) -> bool {
    p.join("bin/nvcc").exists() || p.join("bin/nvcc.exe").exists()
}

fn find_windows_msvc_bin_dir(target_arch: &str) -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    let host_arch = std::env::consts::ARCH;
    if host_arch == target_arch && Command::new("cl.exe").output().is_ok() {
        return None;
    }
    let mut vs_roots = Vec::new();
    let vswhere =
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.exists() {
        let req_comp = if target_arch == "aarch64" {
            "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
        } else {
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        };
        for args in [
            vec![
                "-latest",
                "-products",
                "*",
                "-requires",
                req_comp,
                "-property",
                "installationPath",
            ],
            vec!["-latest", "-products", "*", "-property", "installationPath"],
        ] {
            if let Ok(out) = Command::new(&vswhere).args(&args).output() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        let pb = PathBuf::from(t);
                        if !vs_roots.contains(&pb) {
                            vs_roots.push(pb);
                        }
                    }
                }
            }
        }
    }
    for fb in [
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
    ] {
        vs_roots.push(PathBuf::from(fb));
    }
    let subdirs: &[&str] = if target_arch == "aarch64" {
        &[r"bin\Hostarm64\arm64", r"bin\Hostx64\arm64"]
    } else {
        &[r"bin\Hostx64\x64", r"bin\Hostarm64\x64"]
    };
    for root in vs_roots {
        let msvc_dir = root.join(r"VC\Tools\MSVC");
        if let Ok(rd) = std::fs::read_dir(&msvc_dir) {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            vers.sort();
            for v in vers.into_iter().rev() {
                for sub in subdirs {
                    let bin_dir = v.join(sub);
                    if bin_dir.join("cl.exe").exists() {
                        return Some(bin_dir);
                    }
                }
            }
        }
    }
    None
}

fn find_cuda_root() -> Option<PathBuf> {
    if std::env::var("DK_FORCE_NO_CUDA").as_deref() == Ok("1") {
        return None;
    }
    if let Ok(env_p) = std::env::var("CUDA_PATH").or_else(|_| std::env::var("CUDA_HOME")) {
        let p = PathBuf::from(env_p);
        if has_nvcc(&p) {
            return Some(p);
        }
    }
    if cfg!(windows) {
        let base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(rd) = std::fs::read_dir(&base) {
            let mut versioned: Vec<((u32, u32), PathBuf)> = rd
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().to_string();
                    let ver = parse_cuda_ver_dir(&name, "v")?;
                    has_nvcc(&p).then_some((ver, p))
                })
                .collect();
            versioned.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = versioned.into_iter().next() {
                return Some(best);
            }
        }
    } else {
        let base = PathBuf::from("/usr/local");
        if let Ok(rd) = std::fs::read_dir(&base) {
            let mut versioned: Vec<((u32, u32), PathBuf)> = rd
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().to_string();
                    let ver = parse_cuda_ver_dir(&name, "cuda-")?;
                    has_nvcc(&p).then_some((ver, p))
                })
                .collect();
            versioned.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = versioned.into_iter().next() {
                return Some(best);
            }
        }
        let symlink = PathBuf::from("/usr/local/cuda");
        if has_nvcc(&symlink) {
            return Some(symlink);
        }
    }
    None
}

fn find_cutlass_include() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("CUTLASS_INCLUDE_DIR") {
        let p = PathBuf::from(env_p);
        if p.join("cutlass/version.h").exists() {
            return Some(p);
        }
    }
    for cand in [
        "third_party/cutlass/include",
        "../../third_party/cutlass/include",
        "/opt/cutlass/include",
        "/home/kosin/comfy-vibe-station/.amp/in/issue-484-h3-receipt/flash-attention/csrc/cutlass/include",
        "/home/kosin/SageAttention3/csrc/cutlass/include",
    ] {
        let p = PathBuf::from(cand);
        if p.join("cutlass/version.h").exists() {
            return Some(p);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct NvccCaps {
    has_sm100f: bool,
    has_sm120f: bool,
    has_compress_size: bool,
}

fn probe_nvcc_caps(nvcc: &Path) -> NvccCaps {
    // --list-gpu-code omits family-specific targets. The help lists accepted values.
    let help = Command::new(nvcc)
        .arg("--help")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    NvccCaps {
        has_sm100f: help.contains("'sm_100f'"),
        has_sm120f: help.contains("'sm_120f'"),
        has_compress_size: help.contains("compress-mode"),
    }
}

fn compiler_launcher() -> Option<String> {
    std::env::var("DK_CUDA_COMPILER_LAUNCHER")
        .or_else(|_| std::env::var("CMAKE_CUDA_COMPILER_LAUNCHER"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_nvcc_command(nvcc: &Path, launcher: Option<&str>) -> Command {
    if let Some(l) = launcher {
        let mut cmd = Command::new(l);
        cmd.arg(nvcc);
        cmd
    } else {
        Command::new(nvcc)
    }
}

#[cfg(target_os = "linux")]
fn detect_host_ram_gib() -> Option<u64> {
    let mut bytes: Option<u64> = None;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb_str = rest.split_whitespace().next()?;
                if let Ok(kb) = kb_str.parse::<u64>() {
                    bytes = Some(kb.saturating_mul(1024));
                }
                break;
            }
        }
    }
    if let Ok(cg_max) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        if let Ok(cg_bytes) = cg_max.trim().parse::<u64>() {
            if cg_bytes > 0 {
                bytes = Some(bytes.map_or(cg_bytes, |b| b.min(cg_bytes)));
            }
        }
    }
    bytes.map(|b| (b.saturating_add(512 << 20)) >> 30)
}

#[cfg(windows)]
fn detect_host_ram_gib() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok != 0 && st.ull_total_phys > 0 {
        Some((st.ull_total_phys.saturating_add(512 << 20)) >> 30)
    } else {
        None
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn detect_host_ram_gib() -> Option<u64> {
    None
}

fn is_heavy_cutlass_tu(stem: &str) -> bool {
    matches!(
        stem,
        "quant4"
            | "fa_tma_ws"
            | "sage3_nvfp4"
            | "ck_cutlass_int8"
            | "ck_int8_linear"
            | "fa2_fwd_hdim64"
            | "fa2_fwd_hdim96"
            | "fa2_fwd_hdim128"
            | "fa2_fwd_hdim192"
            | "fa2_fwd_hdim256"
    )
}

fn choose_nvcc_parallelism(fatbin: bool) -> (usize, usize, usize) {
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let in_ci = std::env::var_os("GITHUB_ACTIONS").is_some() || std::env::var_os("CI").is_some();
    let ram_gib = detect_host_ram_gib().unwrap_or(if in_ci { 16 } else { 32 });

    let (auto_workers, auto_light_threads, auto_heavy_threads) = if !fatbin {
        let w = if ram_gib <= 20 {
            cores.clamp(1, 2)
        } else if ram_gib <= 48 {
            cores.clamp(2, 4)
        } else {
            cores.clamp(4, 16)
        };
        (w, 1, 1)
    } else if ram_gib <= 20 {
        // 16 GiB hosted CI runners: keep at most 2 concurrent heavy CUTLASS cicc
        // instances (~6.5 GiB peak) while using all 4 vCPUs on regular TUs.
        (2.min(cores).max(1), 2, 1)
    } else if ram_gib <= 48 {
        ((cores / 2).clamp(2, 4), 2, 2)
    } else {
        ((cores / 2).clamp(4, 16), 4, 4)
    };

    let workers = std::env::var("DK_NVCC_JOBS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(auto_workers);
    let override_threads = std::env::var("DK_NVCC_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1);
    let light_threads = override_threads.unwrap_or(auto_light_threads);
    let heavy_threads = override_threads.unwrap_or(auto_heavy_threads);
    (workers, light_threads, heavy_threads)
}

fn prepare_windows_cuda_shim(cuda_root: &Path, out_dir: &Path) -> Option<PathBuf> {
    // CUDA 13.0 on Windows declares CUtensorMap_st with alignas(128), which MSVC x64
    // rejects (C2719) in nvcc-generated host stubs for __grid_constant__ kernel params.
    // NVIDIA's cuTensorMapEncodeTiled contract requires 64-byte alignment (128-byte size).
    // Stage a local shadow cuda.h inside OUT_DIR so system headers are never modified.
    let src_cuda_h = cuda_root.join("include/cuda.h");
    let raw = std::fs::read_to_string(&src_cuda_h).ok()?;
    let start_marker = "typedef struct CUtensorMap_st {";
    let end_marker = "} CUtensorMap;";
    let start = raw.find(start_marker)?;
    let tail = &raw[start..];
    let end_rel = tail.find(end_marker)?;
    let block_end = end_rel + end_marker.len();
    let block = &tail[..block_end];
    if !block.contains("alignas(128)") && !block.contains("_Alignas(128)") {
        return None;
    }
    let patched_block = block
        .replace("alignas(128)", "alignas(64)")
        .replace("_Alignas(128)", "_Alignas(64)");
    let mut patched = String::with_capacity(raw.len());
    patched.push_str(&raw[..start]);
    patched.push_str(&patched_block);
    patched.push_str(&tail[block_end..]);

    let shim_dir = out_dir.join("win_cuda_shim");
    std::fs::create_dir_all(&shim_dir).ok()?;
    let shim_cuda_h = shim_dir.join("cuda.h");
    if std::fs::read_to_string(&shim_cuda_h).ok().as_deref() != Some(patched.as_str()) {
        std::fs::write(&shim_cuda_h, patched).ok()?;
    }
    Some(shim_dir)
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let j = i * 4;
            *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            Self::compress(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.state, &self.buf);
        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TuFatbinScope {
    FullAmperePlus,
    HostOnly,
    Sm90Plus,
    Sm120BlockScaledOnly,
}

fn tu_fatbin_scope(stem: &str) -> TuFatbinScope {
    match stem {
        "cudnn_sdpa" => TuFatbinScope::HostOnly,
        "fa_tma_ws" => TuFatbinScope::Sm90Plus,
        "sage3_nvfp4" => TuFatbinScope::Sm120BlockScaledOnly,
        _ => TuFatbinScope::FullAmperePlus,
    }
}

impl TuFatbinScope {
    fn stamp_suffix(self) -> &'static str {
        match self {
            TuFatbinScope::FullAmperePlus => "",
            TuFatbinScope::HostOnly => ";scope=host",
            TuFatbinScope::Sm90Plus => ";scope=sm90p",
            TuFatbinScope::Sm120BlockScaledOnly => ";scope=sm120bs",
        }
    }
}

struct CudaHeaderDigests {
    root: String,
    fa2: String,
    sage3: String,
    ck: String,
}

impl CudaHeaderDigests {
    fn for_source<'a>(&'a self, src: &str) -> &'a str {
        if src.starts_with("cuda/fa2/") {
            &self.fa2
        } else if src.starts_with("cuda/sage3/") {
            &self.sage3
        } else if src.starts_with("cuda/ck/") {
            &self.ck
        } else {
            &self.root
        }
    }
}

fn collect_cuda_headers_recursive(dir: &Path, acc: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                collect_cuda_headers_recursive(&p, acc);
            } else if matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("h" | "cuh" | "hpp")
            ) {
                acc.push(p);
            }
        }
    }
}

fn collect_cuda_headers_shallow(dir: &Path, acc: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file()
                && matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("h" | "cuh" | "hpp")
                )
            {
                acc.push(p);
            }
        }
    }
}

fn hash_header_list(nvcc_ver: &[u8], cutlass_ver: Option<&[u8]>, mut headers: Vec<PathBuf>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(nvcc_ver);
    if let Some(cv) = cutlass_ver {
        hasher.update(b"cutlass:");
        hasher.update(cv);
    }
    headers.sort();
    for hp in headers {
        let rel = hp.to_string_lossy().replace('\\', "/");
        hasher.update(rel.as_bytes());
        hasher.update(&[0]);
        if let Ok(bytes) = std::fs::read(&hp) {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
    }
    hasher.finalize_hex()
}

fn compute_cuda_header_digests(nvcc: &Path, cutlass_inc: Option<&Path>) -> CudaHeaderDigests {
    let nvcc_ver = Command::new(nvcc)
        .arg("--version")
        .output()
        .map(|o| o.stdout)
        .unwrap_or_default();
    let cutlass_ver = cutlass_inc.and_then(|ci| std::fs::read(ci.join("cutlass/version.h")).ok());

    let mut root_hdrs = Vec::new();
    collect_cuda_headers_shallow(Path::new("cuda"), &mut root_hdrs);

    let mut fa2_hdrs = root_hdrs.clone();
    collect_cuda_headers_recursive(Path::new("cuda/fa2"), &mut fa2_hdrs);

    let mut sage3_hdrs = root_hdrs.clone();
    collect_cuda_headers_recursive(Path::new("cuda/sage3"), &mut sage3_hdrs);

    let mut ck_hdrs = root_hdrs.clone();
    collect_cuda_headers_recursive(Path::new("cuda/ck"), &mut ck_hdrs);

    CudaHeaderDigests {
        root: hash_header_list(&nvcc_ver, None, root_hdrs),
        fa2: hash_header_list(&nvcc_ver, cutlass_ver.as_deref(), fa2_hdrs),
        sage3: hash_header_list(&nvcc_ver, cutlass_ver.as_deref(), sage3_hdrs),
        ck: hash_header_list(&nvcc_ver, cutlass_ver.as_deref(), ck_hdrs),
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dk_no_cuda)");
    println!("cargo:rustc-check-cfg=cfg(dk_has_cuda_kernels)");
    println!("cargo:rustc-check-cfg=cfg(dk_rocm_kernels)");
    println!("cargo:rustc-check-cfg=cfg(dk_has_metal_kernels)");
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-changed=cuda/sampling.cu");
    println!("cargo:rerun-if-changed=cuda/tela.cu");
    println!("cargo:rerun-if-changed=cuda/quant4.cu");
    println!("cargo:rerun-if-changed=cuda/vae3d_dit_te.cu");
    println!("cargo:rerun-if-changed=cuda/implicit_conv.cu");
    println!("cargo:rerun-if-changed=cuda/cudnn_sdpa.cu");
    println!("cargo:rerun-if-changed=cuda/ck");
    println!("cargo:rerun-if-changed=cuda/fa2");
    println!("cargo:rerun-if-changed=cuda/sage3");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUTLASS_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=DK_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=DK_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=DK_FORCE_NO_CUDA");
    println!("cargo:rerun-if-env-changed=DK_CUDA_COMPILER_LAUNCHER");
    println!("cargo:rerun-if-env-changed=CMAKE_CUDA_COMPILER_LAUNCHER");
    println!("cargo:rerun-if-env-changed=DK_NVCC_JOBS");
    println!("cargo:rerun-if-env-changed=DK_NVCC_THREADS");
    println!("cargo:rerun-if-env-changed=DK_CUDA_OBJ_CACHE_DIR");

    #[cfg(feature = "metal")]
    if build_metal_kernels() {
        println!("cargo:rustc-cfg=dk_has_metal_kernels");
    }
    #[cfg(feature = "rocm")]
    {
        let _ = build_hip::build();
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    }

    let Some(cuda_root) = find_cuda_root() else {
        println!("cargo:warning=CUDA Toolkit (nvcc) not found; building dinkster-kernels without CUDA kernels");
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    };
    println!("cargo:rustc-cfg=dk_has_cuda_kernels");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_windows = target_os == "windows";

    let nvcc_bin = if cfg!(windows) {
        "bin/nvcc.exe"
    } else {
        "bin/nvcc"
    };
    let nvcc = cuda_root.join(nvcc_bin);
    let caps = probe_nvcc_caps(&nvcc);
    let launcher = compiler_launcher();
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cutlass_inc = find_cutlass_include();
    let configured = std::env::var_os("CUTLASS_INCLUDE_DIR").map(PathBuf::from);
    if let Some(dir) = cutlass_inc.as_ref().or(configured.as_ref()) {
        let marker = dir.join("cutlass/version.h");
        println!("cargo:rerun-if-changed={}", marker.display());
    }
    let fatbin = std::env::var("DK_CUDA_FATBIN").as_deref() == Ok("1");
    let default_arch = if caps.has_sm120f { "sm_120f" } else { "sm_120" };
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| default_arch.to_string());
    // A local object can seed the shared cache, so both must agree on COMFY_HAVE_CUTLASS.
    let desired_stamp = format!(
        "cuda={};fatbin={fatbin};arch={arch};120f={};100f={};cmp={};target={target_os}-{target_arch};cutlass={}",
        cuda_root.display(),
        caps.has_sm120f,
        caps.has_sm100f,
        caps.has_compress_size,
        cutlass_inc.is_some()
    );

    let sources: &[(&str, &str)] = &[
        ("kernels", "cuda/kernels.cu"),
        ("sampling", "cuda/sampling.cu"),
        ("tela", "cuda/tela.cu"),
        ("quant4", "cuda/quant4.cu"),
        ("vae3d_dit_te", "cuda/vae3d_dit_te.cu"),
        ("implicit_conv", "cuda/implicit_conv.cu"),
        ("cudnn_sdpa", "cuda/cudnn_sdpa.cu"),
        ("fa2_api", "cuda/fa2/fa2_api.cu"),
        ("fa_tma_ws", "cuda/fa2/fa_tma_ws.cu"),
        ("sage3_nvfp4", "cuda/sage3/sage3_nvfp4.cu"),
        ("fa2_fwd_hdim64", "cuda/fa2/fa2_fwd_hdim64.cu"),
        ("fa2_fwd_hdim96", "cuda/fa2/fa2_fwd_hdim96.cu"),
        ("fa2_fwd_hdim128", "cuda/fa2/fa2_fwd_hdim128.cu"),
        ("fa2_fwd_hdim192", "cuda/fa2/fa2_fwd_hdim192.cu"),
        ("fa2_fwd_hdim256", "cuda/fa2/fa2_fwd_hdim256.cu"),
        ("fa2_splitkv", "cuda/fa2/fa2_splitkv.cu"),
        ("fa2_splitkv_bf16_hdim128", "cuda/fa2/fa2_splitkv_bf16_hdim128.cu"),
        ("fa2_splitkv_fp16_hdim64", "cuda/fa2/fa2_splitkv_fp16_hdim64.cu"),
        ("fa2_splitkv_fp16_hdim128", "cuda/fa2/fa2_splitkv_fp16_hdim128.cu"),
        ("fa2_splitkv_align_bf16_hdim64", "cuda/fa2/fa2_splitkv_align_bf16_hdim64.cu"),
        ("fa2_splitkv_align_bf16_hdim128", "cuda/fa2/fa2_splitkv_align_bf16_hdim128.cu"),
        ("fa2_splitkv_align_fp16_hdim64", "cuda/fa2/fa2_splitkv_align_fp16_hdim64.cu"),
        ("fa2_splitkv_align_fp16_hdim128", "cuda/fa2/fa2_splitkv_align_fp16_hdim128.cu"),
        ("ck_cutlass_int8", "cuda/ck/ops/cutlass_gemm_int8.cu"),
        ("ck_int8_linear", "cuda/ck/ops/int8_linear.cu"),
        ("ck_convrot_fast", "cuda/ck/ops/int8_linear.cu"),
        ("sage_int8_fp8", "cuda/ck/sage_fp8/attention.cu"),
        ("ck_quant_qk_int8", "cuda/ck/sage_attention/quant_qk_int8.cu"),
        ("ck_quant_v_int8", "cuda/ck/sage_attention/quant_v_int8.cu"),
        ("ck_sage_launcher", "cuda/ck/sage_attention/sage_attn_launcher.cu"),
        ("ck_sage_partial", "cuda/ck/sage_attention/sage_attn_partial.cu"),
        ("ck_sol_attn", "cuda/ck/sage_attention/sol_attn.cu"),
        ("ck_sol_preprocess", "cuda/ck/sage_attention/sol_attn_preprocess.cu"),
        ("ck_sol_producer", "cuda/ck/sage_attention/sol_attn_producer.cu"),
        ("ck_sol_vtranspose", "cuda/ck/sage_attention/sol_attn_vtranspose.cu"),
        ("ck_sol_route", "cuda/ck/sage_attention/sol_attn_route.cu"),
        ("ck_sol_exact", "cuda/ck/sage_attention/sol_attn_exact.cu"),
        ("ck_sol_token", "cuda/ck/sage_attention/sol_attn_token.cu"),
    ];

    let obj_ext = if is_windows { "obj" } else { "o" };
    let mut obj_paths = Vec::with_capacity(sources.len());
    for (stem, _) in sources {
        obj_paths.push(out_dir.join(format!("{stem}.{obj_ext}")));
    }

    let newest_in_dirs = |dirs: &[&str]| {
        let mut newest = std::time::SystemTime::UNIX_EPOCH;
        for dir in dirs {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("h")
                        || p.extension().and_then(|s| s.to_str()) == Some("cuh")
                    {
                        if let Ok(m) = ent.metadata().and_then(|m| m.modified()) {
                            if m > newest {
                                newest = m;
                            }
                        }
                    }
                }
            }
        }
        newest
    };
    let fa2_header_mtime = newest_in_dirs(&["cuda/fa2"]);
    let sage3_header_mtime = newest_in_dirs(&["cuda/sage3"]);
    let ck_header_mtime = newest_in_dirs(&[
        "cuda/ck", "cuda/ck/ops", "cuda/ck/sage_attention",
        "cuda/ck/sage_fp8", "cuda/ck/sage_fp8/qattn",
    ]);

    let msvc_bin = find_windows_msvc_bin_dir(&target_arch);
    let win_cuda_shim = if is_windows {
        prepare_windows_cuda_shim(&cuda_root, &out_dir)
    } else {
        None
    };
    let nvcc_path_env = if is_windows {
        let cur_path = std::env::var("PATH").unwrap_or_default();
        Some(format!(
            "{};{};{}",
            cuda_root.join("bin").display(),
            cuda_root.join(r"nvvm\bin").display(),
            cur_path
        ))
    } else {
        None
    };

    let obj_cache_dir = match std::env::var("DK_CUDA_OBJ_CACHE_DIR") {
        Ok(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Err(_) => out_dir.ancestors().nth(3).map(|p| p.join(".cuda-obj-cache")),
    };
    if let Some(ref cdir) = obj_cache_dir {
        let _ = std::fs::create_dir_all(cdir);
    }
    let header_digests = obj_cache_dir
        .as_ref()
        .map(|_| compute_cuda_header_digests(&nvcc, cutlass_inc.as_deref()));

    let (num_workers, light_threads, heavy_threads) = choose_nvcc_parallelism(fatbin);
    eprintln!(
        "[dinkster-kernels] Compiling {} CUDA translation units with workers={}, threads=({}/{}) (fatbin={}, win_shim={})",
        sources.len(),
        num_workers,
        light_threads,
        heavy_threads,
        fatbin,
        win_cuda_shim.is_some()
    );

    let active_cache_files: std::sync::Mutex<Vec<String>> =
        std::sync::Mutex::new(Vec::with_capacity(sources.len()));
    let next_idx = AtomicUsize::new(0);
    let cuda_inc = cuda_root.join("include");
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_workers);
        for worker_id in 0..num_workers {
            let next_idx_ref = &next_idx;
            let nvcc_ref = &nvcc;
            let launcher_ref = launcher.as_deref();
            let cuda_inc_ref = &cuda_inc;
            let cutlass_inc_ref = cutlass_inc.as_deref();
            let arch_ref = arch.as_str();
            let msvc_bin_ref = msvc_bin.as_deref();
            let win_shim_ref = win_cuda_shim.as_deref();
            let nvcc_path_ref = nvcc_path_env.as_deref();
            let out_dir_ref = &out_dir;
            let desired_stamp_base = desired_stamp.as_str();
            let obj_paths_ref = &obj_paths;
            let obj_cache_ref = obj_cache_dir.as_deref();
            let header_digests_ref = header_digests.as_ref();
            let active_cache_ref = &active_cache_files;

            handles.push(s.spawn(move || {
                loop {
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= sources.len() {
                        break;
                    }
                    let (stem, src) = sources[idx];
                    let obj_path = &obj_paths_ref[idx];
                    let obj_stamp_path = out_dir_ref.join(format!("{stem}.stamp"));
                    let scope = tu_fatbin_scope(stem);
                    let need_blackwell_blockscaled = matches!(
                        stem, "quant4" | "sage3_nvfp4" | "fa_tma_ws" | "ck_convrot_fast"
                    );
                    let uses_tma = need_blackwell_blockscaled
                        || stem == "ck_int8_linear"
                        || stem == "ck_cutlass_int8";
                    let scope_sfx = if stem == "ck_int8_linear" {
                        ";convrot=fast"
                    } else if fatbin {
                        scope.stamp_suffix()
                    } else {
                        ""
                    };
                    let desired_stamp = format!(
                        "{desired_stamp_base};blkscaled={need_blackwell_blockscaled};zccpp={};wintm64={}{scope_sfx}",
                        is_windows && uses_tma,
                        win_shim_ref.is_some()
                    );

                    let cache_key_name =
                        if let (Some(_), Some(hdigs)) = (obj_cache_ref, header_digests_ref) {
                            let hdig = hdigs.for_source(src);
                            let mut h = Sha256::new();
                            // v2 could contain a stub under a real kernel's key or vice versa.
                            h.update(b"dk-cuda-obj-v3:");
                            h.update(hdig.as_bytes());
                            h.update(b";stamp=");
                            h.update(desired_stamp.as_bytes());
                            h.update(b";stem=");
                            h.update(stem.as_bytes());
                            h.update(b";src=");
                            if let Ok(src_bytes) = std::fs::read(src) {
                                h.update(&src_bytes);
                            }
                            let key = h.finalize_hex();
                            let fname = format!("{stem}-{key}.{obj_ext}");
                            if let Ok(mut guard) = active_cache_ref.lock() {
                                guard.push(fname.clone());
                            }
                            Some(fname)
                        } else {
                            None
                        };

                    let obj_stamp_ok =
                        std::fs::read_to_string(&obj_stamp_path).ok().as_deref()
                            == Some(desired_stamp.as_str());
                    if obj_stamp_ok {
                        if let (Ok(om), Ok(sm)) = (
                            std::fs::metadata(obj_path).and_then(|m| m.modified()),
                            std::fs::metadata(src).and_then(|m| m.modified()),
                        ) {
                            let dep_m = if src.starts_with("cuda/fa2/") {
                                sm.max(fa2_header_mtime)
                            } else if src.starts_with("cuda/sage3/") {
                                sm.max(sage3_header_mtime)
                            } else if src.starts_with("cuda/ck/") {
                                sm.max(ck_header_mtime)
                            } else {
                                sm
                            };
                            if om >= dep_m {
                                if let (Some(cdir), Some(ref fname)) =
                                    (obj_cache_ref, &cache_key_name)
                                {
                                    let entry = cdir.join(fname);
                                    if !entry.exists() {
                                        let _ = std::fs::copy(obj_path, &entry);
                                    }
                                }
                                continue;
                            }
                        }
                    }

                    let cache_entry_path =
                        if let (Some(cdir), Some(fname)) = (obj_cache_ref, cache_key_name) {
                            let entry = cdir.join(fname);
                            if let Ok(meta) = std::fs::metadata(&entry) {
                                if meta.len() > 0 && std::fs::copy(&entry, obj_path).is_ok() {
                                    std::fs::write(&obj_stamp_path, &desired_stamp)
                                        .expect("Failed to write per-object arch stamp");
                                    continue;
                                }
                            }
                            Some(entry)
                        } else {
                            None
                        };

                    let mut cmd = build_nvcc_command(nvcc_ref, launcher_ref);
                    if let Some(bin_dir) = msvc_bin_ref {
                        cmd.arg("-ccbin").arg(bin_dir);
                    }
                    if let Some(p) = nvcc_path_ref {
                        cmd.env("PATH", p);
                    }
                    cmd.args([
                        "-O3",
                        "-DNDEBUG",
                        "-std=c++20",
                        "-U__CUDA_NO_HALF_OPERATORS__",
                        "-U__CUDA_NO_HALF_CONVERSIONS__",
                        "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                        "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                        "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                        "--expt-relaxed-constexpr",
                        "--expt-extended-lambda",
                        "--use_fast_math",
                    ]);
                    if caps.has_compress_size {
                        cmd.arg("--compress-mode=size");
                    }
                    if stem == "ck_int8_linear" {
                        cmd.arg("-DCOMFY_HAVE_CONVROT_BF16");
                    } else if stem == "ck_convrot_fast" {
                        cmd.arg("-DCOMFY_BUILD_CONVROT_FAST");
                    }
                    if fatbin {
                        match scope {
                            TuFatbinScope::HostOnly => {
                                cmd.args([
                                    "--threads",
                                    "1",
                                    "-gencode=arch=compute_80,code=sm_80",
                                ]);
                            }
                            TuFatbinScope::Sm120BlockScaledOnly => {
                                cmd.args(["--threads", "1"]);
                                if caps.has_sm120f {
                                    cmd.args([
                                        "-gencode=arch=compute_120f,code=sm_120f",
                                        "-gencode=arch=compute_120,code=compute_120",
                                        "-DDK_HAVE_SM120A_FP4=1",
                                    ]);
                                } else {
                                    cmd.args([
                                        "-gencode=arch=compute_120a,code=sm_120a",
                                        "-gencode=arch=compute_120,code=compute_120",
                                        "-DDK_HAVE_SM120A_FP4=1",
                                    ]);
                                }
                            }
                            TuFatbinScope::Sm90Plus => {
                                let inner_threads = heavy_threads;
                                cmd.arg("--threads").arg(inner_threads.to_string());
                                cmd.arg("-gencode=arch=compute_90,code=sm_90");
                                if caps.has_sm100f {
                                    cmd.arg("-gencode=arch=compute_100f,code=sm_100f");
                                }
                                if caps.has_sm120f {
                                    cmd.args([
                                        "-gencode=arch=compute_120f,code=sm_120f",
                                        "-gencode=arch=compute_120,code=compute_120",
                                        "-DDK_HAVE_SM120A_FP4=1",
                                    ]);
                                } else {
                                    cmd.args([
                                        "-gencode=arch=compute_120a,code=sm_120a",
                                        "-gencode=arch=compute_120,code=compute_120",
                                        "-DDK_HAVE_SM120A_FP4=1",
                                    ]);
                                }
                            }
                            TuFatbinScope::FullAmperePlus => {
                                let inner_threads = if is_heavy_cutlass_tu(stem) {
                                    heavy_threads
                                } else {
                                    light_threads
                                };
                                cmd.arg("--threads").arg(inner_threads.to_string());
                                cmd.args([
                                    "-gencode=arch=compute_80,code=sm_80",
                                    "-gencode=arch=compute_86,code=sm_86",
                                    "-gencode=arch=compute_89,code=sm_89",
                                    "-gencode=arch=compute_90,code=sm_90",
                                ]);
                                if caps.has_sm100f {
                                    cmd.arg("-gencode=arch=compute_100f,code=sm_100f");
                                }
                                if need_blackwell_blockscaled {
                                    if caps.has_sm120f {
                                        cmd.args([
                                            "-gencode=arch=compute_120f,code=sm_120f",
                                            "-gencode=arch=compute_120,code=compute_120",
                                            "-DDK_HAVE_SM120A_FP4=1",
                                        ]);
                                    } else {
                                        cmd.args([
                                            "-gencode=arch=compute_120a,code=sm_120a",
                                            "-gencode=arch=compute_120,code=compute_120",
                                            "-DDK_HAVE_SM120A_FP4=1",
                                        ]);
                                    }
                                } else if caps.has_sm120f {
                                    cmd.args([
                                        "-gencode=arch=compute_120f,code=sm_120f",
                                        "-gencode=arch=compute_120,code=compute_120",
                                    ]);
                                } else {
                                    cmd.args([
                                        "-gencode=arch=compute_120,code=sm_120",
                                        "-gencode=arch=compute_120,code=compute_120",
                                    ]);
                                }
                            }
                        }
                    } else if need_blackwell_blockscaled
                        && (arch_ref == "sm_120" || arch_ref == "sm_120f" || arch_ref == "sm_120a")
                    {
                        if caps.has_sm120f && arch_ref != "sm_120a" {
                            cmd.args([
                                "-gencode=arch=compute_120f,code=sm_120f",
                                "-DDK_HAVE_SM120A_FP4=1",
                            ]);
                        } else {
                            cmd.args([
                                "-gencode=arch=compute_120a,code=sm_120a",
                                "-DDK_HAVE_SM120A_FP4=1",
                            ]);
                        }
                    } else if need_blackwell_blockscaled
                        && (arch_ref == "sm_121" || arch_ref == "sm_121a")
                    {
                        if caps.has_sm120f && arch_ref == "sm_121" {
                            cmd.args([
                                "-gencode=arch=compute_120f,code=sm_120f",
                                "-DDK_HAVE_SM120A_FP4=1",
                            ]);
                        } else {
                            cmd.args([
                                "-gencode=arch=compute_121a,code=sm_121a",
                                "-DDK_HAVE_SM120A_FP4=1",
                            ]);
                        }
                    } else if let Some(code_num) = arch_ref.strip_prefix("sm_") {
                        cmd.arg(format!("-gencode=arch=compute_{code_num},code=sm_{code_num}"));
                    } else {
                        cmd.arg(format!("-arch={arch_ref}"));
                    }
                    // Keep SM120's packed S2F6 conversion alongside the family fallback.
                    if stem == "ck_convrot_fast" && caps.has_sm120f
                        && (fatbin || matches!(arch_ref, "sm_120" | "sm_120f"))
                    {
                        cmd.arg("-gencode=arch=compute_120a,code=sm_120a");
                    }
                    if is_windows {
                        cmd.args([
                            "-D_USE_MATH_DEFINES",
                            "-Xcompiler=/MD",
                            "-Xcompiler=/Zc:preprocessor",
                            "-Xcompiler=/Zc:__cplusplus",
                            "-Xcompiler=/permissive",
                            "--diag-suppress=177",
                            "--diag-suppress=2908",
                        ]);
                    } else {
                        cmd.args(["--diag-suppress=2908", "-Xcompiler", "-fPIC"]);
                    }
                    if let Some(shim_dir) = win_shim_ref {
                        cmd.arg("-I").arg(shim_dir);
                        cmd.arg("--pre-include=cuda.h");
                    }
                    cmd.arg("-I").arg(cuda_inc_ref);
                    cmd.arg("-I").arg(Path::new("cuda/fa2"));
                    cmd.arg("-I").arg(Path::new("cuda/sage3"));
                    cmd.arg("-I").arg(Path::new("cuda/ck"));
                    cmd.arg("-I").arg(Path::new("cuda/ck/ops"));
                    cmd.arg("-I").arg(Path::new("cuda/ck/sage_attention"));
                    if let Some(ci) = cutlass_inc_ref {
                        cmd.arg("-DCOMFY_HAVE_CUTLASS");
                        cmd.arg("-I").arg(ci);
                    }
                    cmd.arg("-c").arg(src).arg("-o").arg(obj_path);
                    let out = cmd
                        .output()
                        .unwrap_or_else(|e| panic!("Failed to invoke nvcc on {src}: {e}"));
                    if !out.status.success() {
                        panic!(
                            "nvcc failed compiling {stem} ({src}):\nstdout:\n{}\nstderr:\n{}",
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        );
                    }
                    if let Some(entry) = cache_entry_path {
                        let tmp = entry.with_extension(format!(
                            "tmp.{}.{}",
                            std::process::id(),
                            worker_id
                        ));
                        if std::fs::copy(obj_path, &tmp).is_ok() {
                            let _ = std::fs::rename(&tmp, &entry);
                            let _ = std::fs::remove_file(&tmp);
                        }
                    }
                    std::fs::write(&obj_stamp_path, &desired_stamp)
                        .expect("Failed to write per-object arch stamp");
                }
            }));
        }
        for h in handles {
            h.join().expect("nvcc worker thread panicked");
        }
    });

    if let Some(ref cdir) = obj_cache_dir {
        if let Ok(active) = active_cache_files.into_inner() {
            if let Ok(rd) = std::fs::read_dir(cdir) {
                for ent in rd.flatten() {
                    let fname = ent.file_name().to_string_lossy().to_string();
                    let is_obj = fname.ends_with(&format!(".{obj_ext}"));
                    if is_obj && !active.iter().any(|a| a == &fname) {
                        let _ = std::fs::remove_file(ent.path());
                    }
                }
            }
        }
    }

    if is_windows {
        let lib_path = out_dir.join("dk_kernels_cuda.lib");
        let lib_exe = msvc_bin
            .as_ref()
            .map(|d| d.join("lib.exe"))
            .filter(|p: &PathBuf| p.exists())
            .unwrap_or_else(|| PathBuf::from("lib.exe"));
        let mut cmd = Command::new(&lib_exe);
        cmd.arg(format!("/OUT:{}", lib_path.display()));
        for obj in &obj_paths {
            cmd.arg(obj);
        }
        let status = cmd.status().expect("Failed to execute lib.exe");
        assert!(
            status.success(),
            "lib.exe failed archiving dk_kernels_cuda.lib"
        );
    } else {
        let lib_path = out_dir.join("libdk_kernels_cuda.a");
        let mut cmd = Command::new("ar");
        cmd.arg("crus").arg(&lib_path);
        for obj in &obj_paths {
            cmd.arg(obj);
        }
        let status = cmd.status().expect("Failed to execute ar");
        assert!(status.success(), "ar failed archiving libdk_kernels_cuda.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dk_kernels_cuda");
    if is_windows {
        let cuda_lib = if target_arch == "aarch64" && cuda_root.join("lib/arm64").exists() {
            cuda_root.join("lib/arm64")
        } else {
            cuda_root.join("lib/x64")
        };
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        if cuda_lib.join("cudart_static.lib").exists() {
            println!("cargo:rustc-link-lib=static=cudart_static");
        } else {
            println!("cargo:rustc-link-lib=dylib=cudart");
        }
        println!("cargo:rustc-link-lib=dylib=advapi32");
        println!("cargo:rustc-link-lib=dylib=user32");
    } else {
        let cuda_lib = if target_arch == "aarch64"
            && !cuda_root.join("lib64").exists()
            && cuda_root.join("targets/sbsa-linux/lib").exists()
        {
            cuda_root.join("targets/sbsa-linux/lib")
        } else {
            cuda_root.join("lib64")
        };
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        let sys_dirs: &[&str] = if target_arch == "aarch64" {
            &[
                "/lib/aarch64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
                "/usr/lib64",
            ]
        } else {
            &[
                "/lib/x86_64-linux-gnu",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib64",
            ]
        };
        let mut found_driver_libcuda = false;
        for d in sys_dirs {
            let dp = Path::new(d);
            if dp.exists() {
                println!("cargo:rustc-link-search=native={d}");
                if dp.join("libcuda.so").exists() || dp.join("libcuda.so.1").exists() {
                    found_driver_libcuda = true;
                }
            }
        }
        let stubs_dir = cuda_lib.join("stubs");
        if !found_driver_libcuda && stubs_dir.exists() {
            println!("cargo:rustc-link-search=native={}", stubs_dir.display());
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN:{}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        if cuda_lib.join("libcudart_static.a").exists() {
            println!("cargo:rustc-link-lib=static=cudart_static");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=rt");
            println!("cargo:rustc-link-lib=dylib=pthread");
        } else {
            println!("cargo:rustc-link-lib=dylib=cudart");
        }
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
