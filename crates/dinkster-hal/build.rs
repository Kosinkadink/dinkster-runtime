use std::path::PathBuf;
use std::process::Command;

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
    let arch = std::env::var("DK_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());

    let need_compile = match (
        std::fs::metadata(&obj_path).and_then(|m| m.modified()),
        std::fs::metadata("cuda/hal.cu").and_then(|m| m.modified()),
    ) {
        (Ok(om), Ok(sm)) => om < sm,
        _ => true,
    };

    if need_compile {
        let mut cmd = Command::new(&nvcc);
        cmd.args([
            "-O3",
            "-DNDEBUG",
            "-std=c++17",
            &format!("-arch={arch}"),
            "-I",
            cuda_root.join("include").to_str().unwrap(),
        ]);
        if cfg!(windows) {
            cmd.args(["-Xcompiler=/Zc:preprocessor", "--diag-suppress=177"]);
        } else {
            cmd.args(["-Xcompiler", "-fPIC"]);
        }
        cmd.args(["-c", "cuda/hal.cu", "-o", obj_path.to_str().unwrap()]);
        let status = cmd.status().expect("Failed to execute nvcc");
        assert!(status.success(), "nvcc failed compiling hal.cu");
    }

    if cfg!(windows) {
        let lib_path = out_dir.join("dk_hal_cuda.lib");
        let status = Command::new("lib.exe")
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
        println!("cargo:rustc-link-lib=dylib=dxgi");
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
