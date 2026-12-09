<#
.SYNOPSIS
    Reproducible Windows build script for dinkster-runtime (Windows x86_64 and Windows ARM64 RTX Spark).
.DESCRIPTION
    Auto-discovers Visual Studio 2022 BuildTools, CUDA 13.x / 12.9+, and optional sccache/ccache,
    compiles dinkster-cli.exe and dinkster_ffi.dll with zero warnings, and stages artifacts into dist/.
#>
param(
    [ValidateSet("x64", "arm64")]
    [string]$Arch = $(if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }),
    [ValidateSet("cuda", "rocm", "xpu", "vulkan")]
    [string]$Backend = "cuda",
    [switch]$Fatbin,
    [string]$CudaArch = "",
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    $RustTarget = if ($Arch -eq "arm64") { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }

    if (-not $env:DK_CUDA_COMPILER_LAUNCHER) {
        if (Get-Command sccache -ErrorAction SilentlyContinue) {
            $env:DK_CUDA_COMPILER_LAUNCHER = "sccache"
        } elseif (Get-Command ccache -ErrorAction SilentlyContinue) {
            $env:DK_CUDA_COMPILER_LAUNCHER = "ccache"
        }
    }

    $env:DK_CUDA_FATBIN = if ($Fatbin) { "1" } else { "0" }
    if ($CudaArch -ne "") {
        $env:DK_CUDA_ARCH = $CudaArch
    }
    $env:RUSTFLAGS = "-D warnings"

    $FeatureArgs = if ($Backend -eq "cuda") {
        @()
    } else {
        @("--no-default-features", "--features", $Backend)
    }

    Write-Host "[dinkster-windows] Building target=$RustTarget backend=$Backend fatbin=$($env:DK_CUDA_FATBIN)..."
    if ($RunTests) {
        & cargo build --release --target $RustTarget --workspace --tests @FeatureArgs
        if ($LASTEXITCODE -ne 0) { throw "cargo build --tests failed ($LASTEXITCODE)" }
        & cargo test --release --target $RustTarget -p dinkster-hal --lib @FeatureArgs
        if ($LASTEXITCODE -ne 0) { throw "dinkster-hal tests failed ($LASTEXITCODE)" }
        & cargo test --release --target $RustTarget -p dinkster-kernels --lib @FeatureArgs
        if ($LASTEXITCODE -ne 0) { throw "dinkster-kernels tests failed ($LASTEXITCODE)" }
    } else {
        & cargo build --release --target $RustTarget -p dinkster-cli -p dinkster-ffi @FeatureArgs
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
    }

    $DistDir = Join-Path $RepoRoot "dist\windows-$Arch"
    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
    $OutDir = Join-Path $RepoRoot "target\$RustTarget\release"
    Copy-Item -Force (Join-Path $OutDir "dinkster-cli.exe") (Join-Path $DistDir "dinkster-cli.exe")
    $DllPath = Join-Path $OutDir "dinkster_ffi.dll"
    if (Test-Path $DllPath) {
        Copy-Item -Force $DllPath (Join-Path $DistDir "dinkster_ffi.dll")
    }
    Get-ChildItem $DistDir | Format-Table Name, Length, LastWriteTime
} finally {
    Pop-Location
}
