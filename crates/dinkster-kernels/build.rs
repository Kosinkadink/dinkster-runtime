use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");

    let cuda_root = PathBuf::from("/usr/local/cuda-12.9");
    let nvcc = cuda_root.join("bin/nvcc");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("kernels.o");
    let lib_path = out_dir.join("libdk_kernels_cuda.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            "-arch=sm_120",
            "--expt-relaxed-constexpr",
            "-Xcompiler",
            "-fPIC",
            "-I",
            cuda_root.join("include").to_str().unwrap(),
            "-c",
            "cuda/kernels.cu",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute nvcc");
    assert!(status.success(), "nvcc failed compiling kernels.cu");

    let status = Command::new("ar")
        .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("Failed to execute ar");
    assert!(status.success(), "ar failed archiving libdk_kernels_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dk_kernels_cuda");
}
