use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

fn find_windows_msvc_bin_dir() -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    if Command::new("cl.exe").output().is_ok() {
        return None;
    }
    let mut vs_roots = Vec::new();
    let vswhere = PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.exists() {
        if let Ok(out) = Command::new(&vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let t = line.trim();
                if !t.is_empty() {
                    vs_roots.push(PathBuf::from(t));
                }
            }
        }
    }
    for fb in [
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
    ] {
        vs_roots.push(PathBuf::from(fb));
    }
    for root in vs_roots {
        let msvc_dir = root.join(r"VC\Tools\MSVC");
        if let Ok(rd) = std::fs::read_dir(&msvc_dir) {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            vers.sort();
            for v in vers.into_iter().rev() {
                let bin_dir = v.join(r"bin\Hostx64\x64");
                if bin_dir.join("cl.exe").exists() {
                    return Some(bin_dir);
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
        if p.join("bin/nvcc").exists() || p.join("bin/nvcc.exe").exists() {
            return Some(p);
        }
    }
    for cand in ["/usr/local/cuda-12.9", "/usr/local/cuda"] {
        let p = PathBuf::from(cand);
        if p.join("bin/nvcc").exists() {
            return Some(p);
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

    let Some(cuda_root) = find_cuda_root() else {
        println!("cargo:warning=CUDA Toolkit (nvcc) not found; building dinkster-kernels with CPU stubs");
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    };

    let nvcc_bin = if cfg!(windows) { "bin/nvcc.exe" } else { "bin/nvcc" };
    let nvcc = cuda_root.join(nvcc_bin);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cutlass_inc = find_cutlass_include();
    let fatbin = std::env::var("DK_CUDA_FATBIN").as_deref() == Ok("1");
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let desired_stamp = format!("fatbin={fatbin};arch={arch};crt=md");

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

    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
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

    let msvc_bin = find_windows_msvc_bin_dir();
    let nvcc_path_env = if cfg!(windows) {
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

    // Compile all CUDA translation units in parallel across host cores!
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(sources.len());
        for ((stem, src), obj_path) in sources.iter().zip(obj_paths.iter()) {
            let nvcc = nvcc.clone();
            let cuda_inc = cuda_root.join("include");
            let cutlass_inc = cutlass_inc.clone();
            let arch = arch.clone();
            let msvc_bin = msvc_bin.clone();
            let nvcc_path_env = nvcc_path_env.clone();
            let obj_stamp_path = out_dir.join(format!("{stem}.stamp"));
            let need_sm120a =
                *stem == "quant4" || *stem == "sage3_nvfp4" || *stem == "fa_tma_ws";
            let uses_tma = need_sm120a || *stem == "ck_int8_linear" || *stem == "ck_cutlass_int8";
            let desired_stamp = if cfg!(windows) && uses_tma {
                format!("{desired_stamp};sm120a={need_sm120a};zccpp=1")
            } else {
                format!("{desired_stamp};sm120a={need_sm120a}")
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
                let mut cmd = Command::new(&nvcc);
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
                if fatbin {
                    cmd.args([
                        "--threads",
                        "4",
                        "-gencode=arch=compute_80,code=sm_80",
                        "-gencode=arch=compute_86,code=sm_86",
                        "-gencode=arch=compute_89,code=sm_89",
                        "-gencode=arch=compute_90,code=sm_90",
                    ]);
                    if need_sm120a {
                        cmd.args([
                            "-gencode=arch=compute_120a,code=sm_120a",
                            "-gencode=arch=compute_120,code=compute_120",
                            "-DDK_HAVE_SM120A_FP4=1",
                        ]);
                    } else {
                        cmd.args([
                            "-gencode=arch=compute_120,code=sm_120",
                            "-gencode=arch=compute_120,code=compute_120",
                        ]);
                    }
                } else if need_sm120a && (arch == "sm_120" || arch == "sm_120a") {
                    cmd.args([
                        "-gencode=arch=compute_120a,code=sm_120a",
                        "-DDK_HAVE_SM120A_FP4=1",
                    ]);
                } else {
                    cmd.arg(&format!("-arch={arch}"));
                }
                if cfg!(windows) {
                    cmd.args([
                        "-D_USE_MATH_DEFINES",
                        "-Xcompiler=/MD",
                        "-Xcompiler=/Zc:preprocessor",
                        "-Xcompiler=/Zc:__cplusplus",
                        "--diag-suppress=177",
                        "--diag-suppress=2908",
                    ]);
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
                let out = cmd.output().unwrap_or_else(|e| panic!("Failed to invoke nvcc on {src}: {e}"));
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

    if cfg!(windows) {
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
        assert!(status.success(), "lib.exe failed archiving dk_kernels_cuda.lib");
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
    if cfg!(windows) {
        let cuda_lib = cuda_root.join("lib/x64");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
    } else {
        let cuda_lib = cuda_root.join("lib64");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-search=native=/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
