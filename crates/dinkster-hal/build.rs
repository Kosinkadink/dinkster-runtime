use std::path::PathBuf;
use std::process::Command;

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

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dk_no_cuda)");
    println!("cargo:rerun-if-changed=cuda/hal.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DK_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=DK_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=DK_FORCE_NO_CUDA");

    let Some(cuda_root) = find_cuda_root() else {
        println!("cargo:warning=CUDA Toolkit (nvcc) not found; building dinkster-hal with CPU stubs");
        println!("cargo:rustc-cfg=dk_no_cuda");
        return;
    };

    let nvcc_bin = if cfg!(windows) { "bin/nvcc.exe" } else { "bin/nvcc" };
    let nvcc = cuda_root.join(nvcc_bin);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let obj_path = out_dir.join(format!("hal.{obj_ext}"));
    let fatbin = std::env::var("DK_CUDA_FATBIN").as_deref() == Ok("1");
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let stamp_path = out_dir.join("hal_arch.stamp");
    let desired_stamp = format!("fatbin={fatbin};arch={arch};crt=md");
    let stamp_changed = std::fs::read_to_string(&stamp_path).ok().as_deref() != Some(desired_stamp.as_str());

    let need_compile = stamp_changed
        || match (
            std::fs::metadata(&obj_path).and_then(|m| m.modified()),
            std::fs::metadata("cuda/hal.cu").and_then(|m| m.modified()),
        ) {
            (Ok(om), Ok(sm)) => om < sm,
            _ => true,
        };

    let msvc_bin = find_windows_msvc_bin_dir();

    if need_compile {
        let mut cmd = Command::new(&nvcc);
        if let Some(ref bin_dir) = msvc_bin {
            cmd.arg("-ccbin").arg(bin_dir);
        }
        if cfg!(windows) {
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
        if fatbin {
            cmd.args([
                "--threads",
                "0",
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_90,code=sm_90",
                "-gencode=arch=compute_120,code=sm_120",
                "-gencode=arch=compute_120,code=compute_120",
            ]);
        } else {
            cmd.arg(format!("-arch={arch}"));
        }
        cmd.args(["-I", cuda_root.join("include").to_str().unwrap()]);
        if cfg!(windows) {
            cmd.args([
                "-D_USE_MATH_DEFINES",
                "-Xcompiler=/MD",
                "-Xcompiler=/Zc:preprocessor",
                "--diag-suppress=177",
            ]);
        } else {
            cmd.args(["-Xcompiler", "-fPIC"]);
        }
        cmd.args(["-c", "cuda/hal.cu", "-o", obj_path.to_str().unwrap()]);
        let status = cmd.status().expect("Failed to execute nvcc");
        assert!(status.success(), "nvcc failed compiling hal.cu");
        std::fs::write(&stamp_path, &desired_stamp).expect("Failed to write hal_arch.stamp");
    }

    if cfg!(windows) {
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
        let cuda_lib = cuda_root.join("lib/x64");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=dk_hal_cuda");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=cublas");
    } else {
        let lib_path = out_dir.join("libdk_hal_cuda.a");
        let status = Command::new("ar")
            .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("Failed to execute ar");
        assert!(status.success(), "ar failed archiving libdk_hal_cuda.a");

        let cuda_lib = cuda_root.join("lib64");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=dk_hal_cuda");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-search=native=/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
