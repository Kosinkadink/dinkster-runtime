use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

#[cfg(feature = "metal")]
#[path = "../dinkster-hal/metal/build_metal.rs"]
mod build_metal;

/// Builds the Metal kernel library, which exports the kernels' C ABI in place of `cuda/`.
/// Returns `false` off macOS, where the `metal` feature keeps the CPU stubs.
#[cfg(feature = "metal")]
fn build_metal_kernels() -> bool {
    if !build_metal::target_is_macos() {
        return false;
    }
    let dir = Path::new("metal");
    let hal_dir = Path::new("../dinkster-hal/metal");
    println!("cargo:rerun-if-changed=../dinkster-hal/metal/dk_metal.h");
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
    build_metal::compile_objc_static("dk_kernels_metal", &objc, &[dir, hal_dir]);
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
    let codes = Command::new(nvcc)
        .arg("--list-gpu-code")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    let help = Command::new(nvcc)
        .arg("--help")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    NvccCaps {
        has_sm100f: codes.lines().any(|l| l.trim() == "sm_100f"),
        has_sm120f: codes.lines().any(|l| l.trim() == "sm_120f"),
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

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dk_no_cuda)");
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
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

    #[cfg(feature = "metal")]
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() && build_metal_kernels() {
        return;
    }
    #[cfg(feature = "rocm")]
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() && build_hip::build() {
        return;
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    }

    let Some(cuda_root) = find_cuda_root() else {
        println!("cargo:warning=CUDA Toolkit (nvcc) not found; building dinkster-kernels with CPU stubs");
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    };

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
    let fatbin = std::env::var("DK_CUDA_FATBIN").as_deref() == Ok("1");
    let default_arch = if caps.has_sm120f { "sm_120f" } else { "sm_120" };
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| default_arch.to_string());
    let desired_stamp = format!(
        "cuda={};fatbin={fatbin};arch={arch};120f={};100f={};cmp={};target={target_os}-{target_arch}",
        cuda_root.display(),
        caps.has_sm120f,
        caps.has_sm100f,
        caps.has_compress_size
    );

    let sources: &[(&str, &str)] = &[
        ("kernels", "cuda/kernels.cu"),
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
        ("ck_quant_qk_int8", "cuda/ck/sage_attention/quant_qk_int8.cu"),
        ("ck_quant_v_int8", "cuda/ck/sage_attention/quant_v_int8.cu"),
        ("ck_sage_launcher", "cuda/ck/sage_attention/sage_attn_launcher.cu"),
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
    let ck_header_mtime = newest_in_dirs(&["cuda/ck", "cuda/ck/ops", "cuda/ck/sage_attention"]);

    let msvc_bin = find_windows_msvc_bin_dir(&target_arch);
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

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(sources.len());
        for ((stem, src), obj_path) in sources.iter().zip(obj_paths.iter()) {
            let nvcc = nvcc.clone();
            let launcher = launcher.clone();
            let cuda_inc = cuda_root.join("include");
            let cutlass_inc = cutlass_inc.clone();
            let arch = arch.clone();
            let target_arch = target_arch.clone();
            let msvc_bin = msvc_bin.clone();
            let nvcc_path_env = nvcc_path_env.clone();
            let obj_stamp_path = out_dir.join(format!("{stem}.stamp"));
            let need_blackwell_blockscaled =
                *stem == "quant4" || *stem == "sage3_nvfp4" || *stem == "fa_tma_ws";
            let uses_tma = need_blackwell_blockscaled
                || *stem == "ck_int8_linear"
                || *stem == "ck_cutlass_int8";
            let desired_stamp = if is_windows && uses_tma {
                format!("{desired_stamp};blkscaled={need_blackwell_blockscaled};zccpp=1")
            } else {
                format!("{desired_stamp};blkscaled={need_blackwell_blockscaled}")
            };
            handles.push(s.spawn(move || {
                let obj_stamp_ok = std::fs::read_to_string(&obj_stamp_path).ok().as_deref()
                    == Some(desired_stamp.as_str());
                if obj_stamp_ok {
                    if let (Ok(om), Ok(sm)) = (
                        std::fs::metadata(&obj_path).and_then(|m| m.modified()),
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
                            return;
                        }
                    }
                }
                let mut cmd = build_nvcc_command(&nvcc, launcher.as_deref());
                if let Some(ref bin_dir) = msvc_bin {
                    cmd.arg("-ccbin").arg(bin_dir);
                }
                if let Some(ref p) = nvcc_path_env {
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
                if fatbin {
                    cmd.args([
                        "--threads",
                        "4",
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
                } else if need_blackwell_blockscaled
                    && (arch == "sm_120" || arch == "sm_120f" || arch == "sm_120a")
                {
                    if caps.has_sm120f && arch != "sm_120a" {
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
                    && (arch == "sm_121" || arch == "sm_121a")
                {
                    if caps.has_sm120f && arch == "sm_121" {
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
                } else if let Some(code_num) = arch.strip_prefix("sm_") {
                    cmd.arg(format!("-gencode=arch=compute_{code_num},code=sm_{code_num}"));
                } else {
                    cmd.arg(format!("-arch={arch}"));
                }
                if is_windows {
                    cmd.args([
                        "-D_USE_MATH_DEFINES",
                        "-Xcompiler=/MD",
                        "-Xcompiler=/Zc:preprocessor",
                        "-Xcompiler=/Zc:__cplusplus",
                        "--diag-suppress=177",
                        "--diag-suppress=2908",
                    ]);
                    if target_arch == "aarch64" {
                        cmd.arg("-Xcompiler=/permissive");
                    }
                } else {
                    cmd.args(["--diag-suppress=2908", "-Xcompiler", "-fPIC"]);
                }
                cmd.arg("-I").arg(&cuda_inc);
                cmd.arg("-I").arg(Path::new("cuda/fa2"));
                cmd.arg("-I").arg(Path::new("cuda/sage3"));
                cmd.arg("-I").arg(Path::new("cuda/ck"));
                cmd.arg("-I").arg(Path::new("cuda/ck/ops"));
                cmd.arg("-I").arg(Path::new("cuda/ck/sage_attention"));
                if let Some(ref ci) = cutlass_inc {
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
                std::fs::write(&obj_stamp_path, &desired_stamp)
                    .expect("Failed to write per-object arch stamp");
            }));
        }
        for h in handles {
            h.join().expect("nvcc worker thread panicked");
        }
    });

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
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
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
