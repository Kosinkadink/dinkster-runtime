#!/usr/bin/env bash
# Reproducible containerized Linux build for dinkster-runtime (manylinux_2_28 + CUDA 13.x + ccache).
# Supports both x86_64 workstations/servers and aarch64 SBSA (NVIDIA DGX Spark GB10 sm_121).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_ARCH="$(uname -m)"
ARCH="${DK_TARGET_ARCH:-${HOST_ARCH}}"
CUDA_MAJOR_MINOR="${DK_DOCKER_CUDA_VERSION:-13-2}"
CUTLASS_REF="${DK_DOCKER_CUTLASS_REF:-v4.2.1}"
WITH_ROCM="${DK_DOCKER_WITH_ROCM:-0}"
FATBIN="${DK_CUDA_FATBIN:-0}"
CUDA_ARCH="${DK_CUDA_ARCH:-}"
FEATURES_ARGS="${DK_CARGO_FEATURES_ARGS:-}"
RUN_TESTS=0
REBUILD_IMAGE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            ARCH="$2"
            shift 2
            ;;
        --cuda)
            CUDA_MAJOR_MINOR="$2"
            shift 2
            ;;
        --fatbin)
            FATBIN=1
            shift
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --with-rocm)
            WITH_ROCM=1
            shift
            ;;
        --features-args)
            FEATURES_ARGS="$2"
            shift 2
            ;;
        --tests)
            RUN_TESTS=1
            shift
            ;;
        --rebuild-image)
            REBUILD_IMAGE=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "${ARCH}" in
    x86_64|amd64)
        MANYLINUX_ARCH="x86_64"
        DOCKER_PLATFORM="linux/amd64"
        ;;
    aarch64|arm64)
        MANYLINUX_ARCH="aarch64"
        DOCKER_PLATFORM="linux/arm64"
        ;;
    *)
        echo "Unsupported target architecture: ${ARCH}" >&2
        exit 2
        ;;
esac

IMAGE_TAG="dinkster-linux-builder:cuda${CUDA_MAJOR_MINOR}-${MANYLINUX_ARCH}"
if [[ "${WITH_ROCM}" == "1" ]]; then
    IMAGE_TAG="${IMAGE_TAG}-rocm"
fi

if [[ "${REBUILD_IMAGE}" == "1" ]] || ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
    echo "[dinkster-docker] Building builder image ${IMAGE_TAG} (${DOCKER_PLATFORM})..."
    docker build \
        --platform "${DOCKER_PLATFORM}" \
        --build-arg "MANYLINUX_ARCH=${MANYLINUX_ARCH}" \
        --build-arg "CUDA_MAJOR_MINOR=${CUDA_MAJOR_MINOR}" \
        --build-arg "CUTLASS_REF=${CUTLASS_REF}" \
        --build-arg "WITH_ROCM=${WITH_ROCM}" \
        -t "${IMAGE_TAG}" \
        -f "${REPO_ROOT}/docker/Dockerfile.linux-builder" \
        "${REPO_ROOT}/docker"
fi

CACHE_ROOT="${DK_DOCKER_CACHE_DIR:-${REPO_ROOT}/.docker-cache/${MANYLINUX_ARCH}}"
TARGET_DIR="${REPO_ROOT}/target-manylinux-${MANYLINUX_ARCH}"
DIST_DIR="${REPO_ROOT}/dist/linux-${MANYLINUX_ARCH}"
mkdir -p \
    "${CACHE_ROOT}/ccache" \
    "${CACHE_ROOT}/cuda-obj" \
    "${CACHE_ROOT}/cargo-registry" \
    "${CACHE_ROOT}/cargo-git" \
    "${TARGET_DIR}" \
    "${DIST_DIR}"

INNER_CMD="set -eux; nvcc --version; rustc --version; ccache --version | head -n 1;"
INNER_CMD="${INNER_CMD} RUSTFLAGS='-D warnings' cargo build --release -p dinkster-cli -p dinkster-ffi ${FEATURES_ARGS};"
if [[ "${RUN_TESTS}" == "1" ]]; then
    INNER_CMD="${INNER_CMD} STUB_ENV=''; if [[ ! -e /dev/nvidiactl ]] && [[ -f /usr/local/cuda/lib64/stubs/libcuda.so ]]; then mkdir -p /tmp/cuda-stubs && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stubs/libcuda.so.1 && STUB_ENV='/tmp/cuda-stubs'; fi;"
    INNER_CMD="${INNER_CMD} RUSTFLAGS='-D warnings' LD_LIBRARY_PATH=\"\${STUB_ENV}:\${LD_LIBRARY_PATH:-}\" cargo test --release -p dinkster-hal --lib ${FEATURES_ARGS};"
    INNER_CMD="${INNER_CMD} RUSTFLAGS='-D warnings' LD_LIBRARY_PATH=\"\${STUB_ENV}:\${LD_LIBRARY_PATH:-}\" cargo test --release -p dinkster-kernels --lib ${FEATURES_ARGS};"
    INNER_CMD="${INNER_CMD} RUSTFLAGS='-D warnings' LD_LIBRARY_PATH=\"\${STUB_ENV}:\${LD_LIBRARY_PATH:-}\" cargo test --release -p dinkster-safetensors --lib;"
fi
INNER_CMD="${INNER_CMD} ccache -s || true;"

echo "[dinkster-docker] Compiling dinkster-runtime inside ${IMAGE_TAG} (fatbin=${FATBIN})..."
docker run --rm \
    --platform "${DOCKER_PLATFORM}" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e CARGO_HOME=/tmp/cargo-home \
    -e CARGO_TARGET_DIR="/target-out" \
    -e CCACHE_DIR=/cache/ccache \
    -e DK_CUDA_OBJ_CACHE_DIR=/cache/cuda-obj \
    -e DK_CUDA_FATBIN="${FATBIN}" \
    -e DK_CUDA_ARCH="${CUDA_ARCH}" \
    -e GITHUB_ACTIONS="${GITHUB_ACTIONS:-}" \
    -e CI="${CI:-}" \
    -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-}" \
    -e DK_NVCC_JOBS="${DK_NVCC_JOBS:-}" \
    -e DK_NVCC_THREADS="${DK_NVCC_THREADS:-}" \
    -v "${REPO_ROOT}:/work" \
    -v "${TARGET_DIR}:/target-out" \
    -v "${CACHE_ROOT}/ccache:/cache/ccache" \
    -v "${CACHE_ROOT}/cuda-obj:/cache/cuda-obj" \
    -v "${CACHE_ROOT}/cargo-registry:/tmp/cargo-home/registry" \
    -v "${CACHE_ROOT}/cargo-git:/tmp/cargo-home/git" \
    "${IMAGE_TAG}" \
    bash -lc "${INNER_CMD}"

cp -f "${TARGET_DIR}/release/dinkster-cli" "${DIST_DIR}/dinkster-cli"
if [[ -f "${TARGET_DIR}/release/libdinkster_ffi.so" ]]; then
    cp -f "${TARGET_DIR}/release/libdinkster_ffi.so" "${DIST_DIR}/libdinkster_ffi.so"
fi

echo "[dinkster-docker] Staged artifacts in ${DIST_DIR}:"
ls -lh "${DIST_DIR}"
