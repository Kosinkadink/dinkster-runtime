# Lane-local toolchain; sourced per command, never from a shell profile.
L=/mnt/data2/agent-lanes/cuda-backend-neutral-20261210
export CARGO_HOME=$L/cargo RUSTUP_HOME=$L/rustup
export PATH=$L/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
export CUDA_PATH=/usr/local/cuda-13.2
