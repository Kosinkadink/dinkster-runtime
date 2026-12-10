use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(feature = "metal")]
#[path = "metal/build_metal.rs"]
mod build_metal;

/// Builds the Metal HAL shim, exporting all HAL C entry points under `dk_metal_hal_*`.
/// Returns `false` off macOS, where the `metal` feature compiles without Objective-C shims.
#[cfg(feature = "metal")]
fn build_metal_hal() -> bool {
    if !build_metal::target_is_macos() {
        return false;
    }
    let dir = Path::new("metal");
    println!("cargo:rerun-if-changed=metal/dk_metal.h");
    println!("cargo:rerun-if-changed=metal/dk_hal_metal_prefix.h");
    build_metal::embed_msl("dk_hal_msl.h", &[("DK_MSL_HAL", &[&dir.join("hal_kernels.metal")])]);
    build_metal::compile_objc_static_with_prefix(
        "dk_hal_metal",
        &[&dir.join("metal_hal.m")],
        &[dir],
        Some(&dir.join("dk_hal_metal_prefix.h")),
    );
    true
}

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

#[cfg(feature = "vulkan")]
include!("vulkan/shader_build.rs");

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dk_no_cuda)");
    #[cfg(feature = "vulkan")]
    {
        let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("vulkan");
        compile_vulkan_shaders(&dir, &[dir.join("common.glsl")], "vk_kernels.rs", "Kernel");
    }
    println!("cargo:rustc-check-cfg=cfg(dk_has_cuda_hal)");
    println!("cargo:rustc-check-cfg=cfg(dk_has_metal_hal)");
    println!("cargo:rerun-if-changed=cuda/hal.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DK_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=DK_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=DK_FORCE_NO_CUDA");
    println!("cargo:rerun-if-env-changed=DK_CUDA_COMPILER_LAUNCHER");
    println!("cargo:rerun-if-env-changed=CMAKE_CUDA_COMPILER_LAUNCHER");

    #[cfg(feature = "metal")]
    if build_metal_hal() {
        println!("cargo:rustc-cfg=dk_has_metal_hal");
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    }

    let Some(cuda_root) = find_cuda_root() else {
        println!(
            "cargo:warning=CUDA Toolkit (nvcc) not found; building dinkster-hal without CUDA HAL"
        );
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    };
    println!("cargo:rustc-cfg=dk_has_cuda_hal");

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
    let obj_ext = if is_windows { "obj" } else { "o" };
    let obj_path = out_dir.join(format!("hal.{obj_ext}"));
    let fatbin = std::env::var("DK_CUDA_FATBIN").as_deref() == Ok("1");
    let default_arch = if caps.has_sm120f { "sm_120f" } else { "sm_120" };
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| default_arch.to_string());
    let stamp_path = out_dir.join("hal_arch.stamp");
    let desired_stamp = format!(
        "cuda={};fatbin={fatbin};arch={arch};120f={};100f={};cmp={};target={target_os}-{target_arch}",
        cuda_root.display(),
        caps.has_sm120f,
        caps.has_sm100f,
        caps.has_compress_size
    );
    let stamp_changed =
        std::fs::read_to_string(&stamp_path).ok().as_deref() != Some(desired_stamp.as_str());

    let need_compile = stamp_changed
        || match (
            std::fs::metadata(&obj_path).and_then(|m| m.modified()),
            std::fs::metadata("cuda/hal.cu").and_then(|m| m.modified()),
        ) {
            (Ok(om), Ok(sm)) => om < sm,
            _ => true,
        };

    let msvc_bin = find_windows_msvc_bin_dir(&target_arch);

    if need_compile {
        let mut cmd = build_nvcc_command(&nvcc, launcher.as_deref());
        if let Some(ref bin_dir) = msvc_bin {
            cmd.arg("-ccbin").arg(bin_dir);
        }
        if is_windows {
            let cur_path = std::env::var("PATH").unwrap_or_default();
            cmd.env(
                "PATH",
                format!(
                    "{};{};{}",
                    cuda_root.join("bin").display(),
                    cuda_root.join(r"nvvm\bin").display(),
                    cur_path
                ),
            );
        }
        cmd.args(["-O3", "-DNDEBUG", "-std=c++17"]);
        if caps.has_compress_size {
            cmd.arg("--compress-mode=size");
        }
        if fatbin {
            cmd.args([
                "--threads",
                "0",
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_90,code=sm_90",
            ]);
            if caps.has_sm100f {
                cmd.arg("-gencode=arch=compute_100f,code=sm_100f");
            }
            if caps.has_sm120f {
                cmd.arg("-gencode=arch=compute_120f,code=sm_120f");
            } else {
                cmd.arg("-gencode=arch=compute_120,code=sm_120");
            }
            cmd.arg("-gencode=arch=compute_120,code=compute_120");
        } else if let Some(code_num) = arch.strip_prefix("sm_") {
            cmd.arg(format!("-gencode=arch=compute_{code_num},code=sm_{code_num}"));
        } else {
            cmd.arg(format!("-arch={arch}"));
        }
        cmd.args(["-I", cuda_root.join("include").to_str().unwrap()]);
        if is_windows {
            cmd.args([
                "-D_USE_MATH_DEFINES",
                "-Xcompiler=/MD",
                "-Xcompiler=/Zc:preprocessor",
                "--diag-suppress=177",
            ]);
            if target_arch == "aarch64" {
                cmd.arg("-Xcompiler=/permissive");
            }
        } else {
            cmd.args(["-Xcompiler", "-fPIC"]);
        }
        cmd.args(["-c", "cuda/hal.cu", "-o", obj_path.to_str().unwrap()]);
        let status = cmd.status().expect("Failed to execute nvcc");
        assert!(status.success(), "nvcc failed compiling hal.cu");
        std::fs::write(&stamp_path, &desired_stamp).expect("Failed to write hal_arch.stamp");
    }

    if is_windows {
        let lib_path = out_dir.join("dk_hal_cuda.lib");
        let lib_exe = msvc_bin
            .as_ref()
            .map(|d| d.join("lib.exe"))
            .filter(|p: &PathBuf| p.exists())
            .unwrap_or_else(|| PathBuf::from("lib.exe"));
        let status = Command::new(&lib_exe)
            .args([
                &format!("/OUT:{}", lib_path.display()),
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to execute lib.exe");
        assert!(status.success(), "lib.exe failed archiving dk_hal_cuda.lib");
        let cuda_lib = if target_arch == "aarch64" && cuda_root.join("lib/arm64").exists() {
            cuda_root.join("lib/arm64")
        } else {
            cuda_root.join("lib/x64")
        };
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=dk_hal_cuda");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        if cuda_lib.join("cudart_static.lib").exists() {
            println!("cargo:rustc-link-lib=static=cudart_static");
        } else {
            println!("cargo:rustc-link-lib=dylib=cudart");
        }
        println!("cargo:rustc-link-lib=dylib=advapi32");
        println!("cargo:rustc-link-lib=dylib=user32");
    } else {
        let lib_path = out_dir.join("libdk_hal_cuda.a");
        let status = Command::new("ar")
            .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("Failed to execute ar");
        assert!(status.success(), "ar failed archiving libdk_hal_cuda.a");

        let cuda_lib = if target_arch == "aarch64"
            && !cuda_root.join("lib64").exists()
            && cuda_root.join("targets/sbsa-linux/lib").exists()
        {
            cuda_root.join("targets/sbsa-linux/lib")
        } else {
            cuda_root.join("lib64")
        };
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=dk_hal_cuda");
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
            // Link against NVIDIA's driver stub inside headless Docker/CI containers without adding
            // `stubs` to DT_RPATH so runtime dlopen/loader resolves the real host driver `libcuda.so.1`.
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
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
