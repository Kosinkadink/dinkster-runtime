# Z-Image masked bypass probe

This experiment runs the Rust adapter runtime inside the Python Z-Image Turbo
denoiser. It needs one BF16 image at a time. The caller supplies the exact image
span from patchification. No text or padding rows enter either low-rank GEMM.
The pixel-art adapter has 210 spatial pairs at 150 fused sites. We report and
exclude its 30 global AdaLN pairs, even for the full-coverage control.

## Build inside an isolated RipperPC lane

Start with a checkout of this branch in `$LANE/runtime`, source the wrapper's
`tools/lane-env.sh "$LANE"`, and use Rust 1.100.1 with CUDA 13.2:

```sh
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export CARGO_HOME="$LANE/cargo" DK_CUDA_ARCH=sm_120 DK_NVCC_JOBS=4
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
git clone --depth 1 --branch v4.2.1 https://github.com/NVIDIA/cutlass.git "$LANE/cutlass"
export CUTLASS_INCLUDE_DIR="$LANE/cutlass/include"
cargo build --locked --release -j6 -p dinkster-ffi --manifest-path "$LANE/runtime/Cargo.toml"
probe="$LANE/runtime/benches/masked_bypass"
cp "$LANE/runtime/target/release/libdinkster_ffi.so" "$probe/"
export PYTHONPATH="$probe:${PYTHONPATH:-}"
```

Use Python 3.12 with torch 2.14.1, safetensors 0.8 and numpy. Link the lane's
`pixel_art_style_z_image_turbo.safetensors` as `$probe/pixel.safetensors`
(SHA256 `09b1b45ceed0202929bca528e51b50208d0160f4e9d2ba0f42cb7e739a43577f`).
Only the joint experiment lead runs `python "$probe/verify.py"` inside the
existing GPU1 claim. It compares the projection output with PyTorch, using a
second distinguishable factor set for the overlap test. It does not generate
images. Do not commit the library or weights.

## Connect the joint harness

Construct `bp = q261.Bypass(dit, [path])` on the 30-block Python model. Use
`bp.configure([mask_hw], [strength])` for one mask per adapter at image patch
resolution. For a window, supply `temporal` as one array per adapter and `frame`
as the global index for the current image. Call `bp.rows(cap_size[0], h, w)`
after patchification and before the joint layers on every pass, including
separate predictions. Use all ones for global image coverage, `bp.disable()`
for no adapter, and `bp.close()` before unloading. Check the `bp.calls` delta
is 150 per enabled denoiser evaluation. The mask limits the projection update;
attention can still carry its effect outside that region in the final image.
