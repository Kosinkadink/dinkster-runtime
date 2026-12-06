use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/hal.cu");

    let cuda_root = PathBuf::from("/usr/local/cuda-12.9");
    let nvcc = cuda_root.join("bin/nvcc");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("hal.o");
    let lib_path = out_dir.join("libdk_hal_cuda.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            "-arch=sm_120",
            "-Xcompiler",
            "-fPIC",
            "-I",
            cuda_root.join("include").to_str().unwrap(),
            "-c",
            "cuda/hal.cu",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute nvcc");
    assert!(status.success(), "nvcc failed compiling hal.cu");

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
