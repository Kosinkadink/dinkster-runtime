#!/usr/bin/env python3
"""Universal ABI-stable `py3-none-<platform>` PEP 427 / PEP 517 wheel builder for `dinkster-runtime`.

Because `dinkster_runtime` communicates exclusively over a pure C-ABI (`libdinkster_ffi` via `ctypes`)
and a binary socket daemon (`dinkster-cli serve` via `DKSV` v1), it never links against `libpython`.
One `py3-none-<platform>` wheel works across Python 3.10, 3.11, 3.12, 3.13, 3.14+ without recompilation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

PKG_NAME = "dinkster_runtime"
DIST_NAME = "dinkster_runtime"
VERSION = "0.1.5"
REPO_ROOT = Path(__file__).resolve().parents[1]


def default_platform_tag() -> str:
    env_tag = os.environ.get("DK_WHEEL_PLAT_TAG")
    if env_tag:
        return env_tag
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "win_amd64" if machine in ("amd64", "x86_64") else f"win_{machine}"
    if sys.platform == "darwin":
        return "macosx_11_0_arm64" if machine in ("arm64", "aarch64") else "macosx_10_15_x86_64"
    if machine in ("x86_64", "amd64"):
        return "manylinux_2_28_x86_64"
    if machine in ("aarch64", "arm64"):
        return "manylinux_2_28_aarch64"
    return f"linux_{machine}"


def _ffi_lib_filename() -> str:
    if sys.platform == "win32":
        return "dinkster_ffi.dll"
    if sys.platform == "darwin":
        return "libdinkster_ffi.dylib"
    return "libdinkster_ffi.so"


def _cli_exe_filename() -> str:
    return "dinkster-cli.exe" if sys.platform == "win32" else "dinkster-cli"


def _locate_target_artifact(filename: str) -> Path | None:
    candidates: list[Path] = []
    env_target = os.environ.get("CARGO_TARGET_DIR")
    if env_target:
        candidates.append(Path(env_target) / "release" / filename)
    candidates.append(REPO_ROOT / "target" / "release" / filename)
    for c in candidates:
        if c.exists():
            return c
    return None


def _ensure_rust_artifacts(build_if_missing: bool, bundle_cli: bool) -> tuple[Path, Path | None]:
    ffi_name = _ffi_lib_filename()
    cli_name = _cli_exe_filename()
    ffi_path = _locate_target_artifact(ffi_name)
    cli_path = _locate_target_artifact(cli_name) if bundle_cli else None

    need_ffi = ffi_path is None
    need_cli = bundle_cli and (cli_path is None)
    if (need_ffi or need_cli) and build_if_missing:
        cmd = ["cargo", "build", "--release", "-p", "dinkster-ffi"]
        if bundle_cli:
            cmd.extend(["-p", "dinkster-cli"])
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        ffi_path = _locate_target_artifact(ffi_name)
        cli_path = _locate_target_artifact(cli_name) if bundle_cli else None

    if ffi_path is None or not ffi_path.exists():
        raise FileNotFoundError(
            f"Missing compiled FFI library '{ffi_name}'. Run `cargo build --release -p dinkster-ffi` first."
        )
    if bundle_cli and (cli_path is None or not cli_path.exists()):
        raise FileNotFoundError(
            f"Missing compiled daemon binary '{cli_name}'. Run `cargo build --release -p dinkster-cli` first."
        )
    return ffi_path, cli_path


def _sha256_b64_nopad(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _write_zip_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    *,
    executable: bool = False,
    records: list[str] | None = None,
) -> None:
    zi = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o755 if executable else 0o644
    zi.external_attr = (mode & 0xFFFF) << 16
    zi.create_system = 3  # Unix permissions bitmask (ignored harmlessly on Windows)
    zf.writestr(zi, data)
    if records is not None:
        records.append(f"{arcname},sha256={_sha256_b64_nopad(data)},{len(data)}")


def create_wheel(
    wheel_directory: str | Path,
    *,
    plat_tag: str | None = None,
    bundle_cli: bool = True,
    include_tokenizers: bool = True,
    build_if_missing: bool = True,
) -> str:
    out_dir = Path(wheel_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_plat = plat_tag or default_platform_tag()
    wheel_tag = f"py3-none-{tag_plat}"
    wheel_filename = f"{DIST_NAME}-{VERSION}-{wheel_tag}.whl"
    wheel_path = out_dir / wheel_filename

    ffi_path, cli_path = _ensure_rust_artifacts(
        build_if_missing=build_if_missing,
        bundle_cli=bundle_cli,
    )

    py_src_dir = REPO_ROOT / "python" / PKG_NAME
    dist_info = f"{DIST_NAME}-{VERSION}.dist-info"
    records: list[str] = []

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8") if (REPO_ROOT / "README.md").exists() else ""
    metadata_text = (
        "Metadata-Version: 2.1\n"
        "Name: dinkster-runtime\n"
        f"Version: {VERSION}\n"
        "Summary: Native Rust and CUDA unified inference engine for Diffusion, 2D/3D VAEs, and 4-bit Multimodal VLMs/LLMs\n"
        "Home-page: https://github.com/Kosinkadink/dinkster-runtime\n"
        "Author: Kosinkadink\n"
        "License: Apache-2.0\n"
        "Requires-Python: >=3.10\n"
        "Provides-Extra: text\n"
        "Requires-Dist: tokenizers>=0.23,<1; extra == 'text'\n"
        "Description-Content-Type: text/markdown\n\n"
        f"{readme_text}"
    )
    wheel_meta_text = (
        "Wheel-Version: 1.0\n"
        f"Generator: dinkster-build-wheel {VERSION}\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {wheel_tag}\n"
    )

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted(py_src_dir.rglob("*.py")):
            rel = py_file.relative_to(py_src_dir).as_posix()
            _write_zip_entry(
                zf,
                f"{PKG_NAME}/{rel}",
                py_file.read_bytes(),
                executable=False,
                records=records,
            )

        _write_zip_entry(
            zf,
            f"{PKG_NAME}/_bin/{ffi_path.name}",
            ffi_path.read_bytes(),
            executable=True,
            records=records,
        )
        if cli_path is not None:
            _write_zip_entry(
                zf,
                f"{PKG_NAME}/_bin/{cli_path.name}",
                cli_path.read_bytes(),
                executable=True,
                records=records,
            )

        tok_dir = REPO_ROOT / "assets" / "tokenizer"
        if include_tokenizers and tok_dir.is_dir():
            for asset in sorted(tok_dir.iterdir()):
                if asset.is_file():
                    _write_zip_entry(
                        zf,
                        f"{PKG_NAME}/assets/tokenizer/{asset.name}",
                        asset.read_bytes(),
                        executable=False,
                        records=records,
                    )

        if (REPO_ROOT / "LICENSE").exists():
            _write_zip_entry(
                zf,
                f"{dist_info}/LICENSE",
                (REPO_ROOT / "LICENSE").read_bytes(),
                executable=False,
                records=records,
            )
        _write_zip_entry(
            zf,
            f"{dist_info}/METADATA",
            metadata_text.encode("utf-8"),
            executable=False,
            records=records,
        )
        _write_zip_entry(
            zf,
            f"{dist_info}/WHEEL",
            wheel_meta_text.encode("utf-8"),
            executable=False,
            records=records,
        )

        record_arc = f"{dist_info}/RECORD"
        records.append(f"{record_arc},,")
        record_bytes = ("\n".join(records) + "\n").encode("utf-8")
        _write_zip_entry(zf, record_arc, record_bytes, executable=False, records=None)

    return wheel_filename


# ============================================================================
# PEP 517 Build-Backend Hooks
# ============================================================================


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def get_requires_for_build_sdist(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    cfg = config_settings or {}
    bundle_cli = str(cfg.get("bundle_cli", os.environ.get("DK_WHEEL_BUNDLE_CLI", "1"))) != "0"
    return create_wheel(wheel_directory, bundle_cli=bundle_cli)


def build_sdist(sdist_directory: str, config_settings: dict[str, Any] | None = None) -> str:
    out_dir = Path(sdist_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    sdist_name = f"{DIST_NAME}-{VERSION}.tar.gz"
    sdist_path = out_dir / sdist_name
    base_prefix = f"{DIST_NAME}-{VERSION}"

    include_roots = ["Cargo.toml", "Cargo.lock", "pyproject.toml", "README.md", "crates", "python", "scripts", "assets"]
    with tarfile.open(sdist_path, "w:gz") as tf:
        for rel_name in include_roots:
            p = REPO_ROOT / rel_name
            if p.exists():
                tf.add(p, arcname=f"{base_prefix}/{rel_name}")
    return sdist_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Build universal py3-none-* wheel for dinkster-runtime.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "target" / "wheels")
    parser.add_argument("--plat-tag", type=str, default=None)
    parser.add_argument("--no-cli", action="store_true", help="Omit dinkster-cli binary from wheel")
    parser.add_argument("--no-tokenizers", action="store_true", help="Omit assets/tokenizer/* from wheel")
    parser.add_argument("--no-cargo-build", action="store_true", help="Require prebuilt target/release binaries")
    args = parser.parse_args()

    whl_name = create_wheel(
        args.out_dir,
        plat_tag=args.plat_tag,
        bundle_cli=not args.no_cli,
        include_tokenizers=not args.no_tokenizers,
        build_if_missing=not args.no_cargo_build,
    )
    whl_path = args.out_dir / whl_name
    size_mib = whl_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[build_wheel] Built {whl_path} ({size_mib:.2f} MiB)")


if __name__ == "__main__":
    main()
