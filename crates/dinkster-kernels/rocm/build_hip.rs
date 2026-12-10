//! Builds the CUDA reference kernels in `cuda/` for AMD GPUs with the HIP compiler.
//!
//! Each source is compiled unchanged except for its inline PTX: every `asm volatile(...)`
//! statement is replaced by a call to the matching `dk_ptx_*` function in `rocm/include/dk_ptx.h`.
//! A PTX template without a translation becomes a call to a function declared with
//! `__attribute__((error))`: code the preprocessor drops (other `__CUDA_ARCH__` levels) is
//! unaffected, and any reachable use fails the build naming the template, so PTX is never
//! silently dropped. Host code reaches the HIP runtime only through `rocm/dk_hip_shim.cpp`, which
//! loads it at run time, so nothing links against ROCm.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Sources compiled for HIP: the portable CUDA translation units and the AMD-specific kernels in
/// `rocm/`, exported under `dk_rocm_k_*` via `rocm/include/dk_rocm_kernel_prefix.h`.
const SOURCES: &[(&str, &str)] = &[
    ("kernels", "cuda/kernels.cu"),
    ("quant4", "cuda/quant4.cu"),
    ("vae3d_dit_te", "cuda/vae3d_dit_te.cu"),
    ("implicit_conv", "cuda/implicit_conv.cu"),
    ("ck_int8_linear", "cuda/ck/ops/int8_linear.cu"),
    ("rocm_flash_attn", "rocm/flash_attn.hip"),
    ("rocm_int8_wmma_gemm", "rocm/int8_wmma_gemm.hip"),
    ("rocm_fp8_dequant", "rocm/fp8_dequant.hip"),
    ("rocm_activation", "rocm/activation.hip"),
];

const DEFAULT_ARCHS: &str = "gfx1100;gfx1151;gfx1201;gfx90a;gfx942";

/// One compile: stem, source, object, stamp file, desired stamp contents and the command.
type HipJob = (String, PathBuf, PathBuf, PathBuf, String, Command);

/// `(normalized PTX template, operand constraints, replacement function)`.
const PTX_TRANSLATIONS: &[(&str, &str, &str)] = &[
    (
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        "dk_ptx_mma_m16n8k16_bf16",
    ),
    (
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        "dk_ptx_mma_m16n8k16_f16",
    ),
    (
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
        "+f,+f,+f,+f,r,r,r,r,r,r",
        "dk_ptx_mma_m16n8k16_bf16_acc",
    ),
    (
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
        "+f,+f,+f,+f,r,r,r,r,r,r",
        "dk_ptx_mma_m16n8k16_f16_acc",
    ),
    (
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
        "+r,+r,+r,+r,r,r,r,r,r,r",
        "dk_ptx_mma_m16n8k32_s8_acc",
    ),
    (
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
        "+f,+f,+f,+f,r,r,r,r,r,r",
        "dk_ptx_mma_m16n8k32_e4m3_acc",
    ),
    (
        "{ .reg .pred p; setp.ne.b32 p, %2, 0; @p cp.async.cg.shared.global [%0], [%1], 16; @!p st.shared.v4.u32 [%0], {0, 0, 0, 0}; }",
        "r,l,r",
        "dk_ptx_cp_async16_zfill",
    ),
    ("cp.async.cg.shared.global [%0], [%1], 16, %2;", "r,l,r", "dk_ptx_cp_async16_src_size"),
    ("cp.async.commit_group;", "", "dk_ptx_cp_async_commit"),
    ("cp.async.wait_group %0;", "n", "dk_ptx_cp_async_wait"),
    ("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];", "=r,=r,r", "dk_ptx_ldmatrix_x2"),
    (
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];",
        "=r,=r,r",
        "dk_ptx_ldmatrix_x2_trans",
    ),
    ("cvt.rni.sat.s8.f32 %0, %1;", "=r,f", "dk_ptx_cvt_rni_sat_s8_f32"),
    ("ex2.approx.ftz.f32 %0, %1;", "=f,f", "dk_ptx_ex2_approx_ftz_f32"),
    ("div.rn.f32 %0, %1, %2;", "=f,f,f", "dk_ptx_div_rn_f32"),
];

fn find_hip_root() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = ["HIP_PATH", "ROCM_PATH"]
        .iter()
        .filter_map(|v| std::env::var_os(v).map(PathBuf::from))
        .collect();
    if cfg!(windows) {
        if let Ok(rd) = std::fs::read_dir(r"C:\Program Files\AMD\ROCm") {
            let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            v.sort();
            roots.extend(v.into_iter().rev());
        }
    } else {
        roots.push(PathBuf::from("/opt/rocm"));
    }
    roots.into_iter().find(|r| hip_clang(r).is_some())
}

/// The HIP-enabled clang inside a ROCm or HIP SDK installation.
fn hip_clang(root: &Path) -> Option<PathBuf> {
    let exe = if cfg!(windows) { "clang++.exe" } else { "clang++" };
    [root.join("lib/llvm/bin"), root.join("llvm/bin"), root.join("bin")]
        .into_iter()
        .map(|d| d.join(exe))
        .find(|p| p.exists())
}

/// Parses `"constraint"(expr)` operands separated by top-level commas.
fn parse_operands(s: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    loop {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') {
            i += 1;
        }
        if i >= b.len() {
            return Ok(out);
        }
        if b[i] != b'"' {
            return Err(format!("expected an operand constraint in `{s}`"));
        }
        let end = s[i + 1..].find('"').ok_or("unterminated constraint")? + i + 1;
        let constraint = s[i + 1..end].to_string();
        i = end + 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b'(' {
            return Err(format!("expected `(` after constraint in `{s}`"));
        }
        let start = i + 1;
        let mut depth = 1;
        i += 1;
        while depth > 0 {
            match b.get(i) {
                Some(b'(') => depth += 1,
                Some(b')') => depth -= 1,
                Some(_) => {}
                None => return Err(format!("unbalanced operand in `{s}`")),
            }
            i += 1;
        }
        out.push((constraint, s[start..i - 1].trim().to_string()));
    }
}

/// Splits an asm body at top-level `:` separators (outside strings and parentheses).
fn split_asm_sections(body: &str) -> Vec<&str> {
    let b = body.as_bytes();
    let (mut depth, mut in_str, mut start) = (0i32, false, 0usize);
    let mut parts = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if c == b'\\' {
                i += 1;
            } else if c == b'"' {
                in_str = false;
            }
        } else {
            match c {
                b'"' => in_str = true,
                b'(' => depth += 1,
                b')' => depth -= 1,
                b':' if depth == 0 => {
                    parts.push(&body[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    parts.push(&body[start..]);
    parts
}

fn template_text(section: &str) -> String {
    let mut text = String::new();
    let mut rest = section;
    while let Some(open) = rest.find('"') {
        let after = &rest[open + 1..];
        let mut close = 0;
        let ab = after.as_bytes();
        while close < ab.len() && ab[close] != b'"' {
            close += if ab[close] == b'\\' { 2 } else { 1 };
        }
        text.push_str(&after[..close.min(ab.len())]);
        text.push(' ');
        rest = &after[(close + 1).min(after.len())..];
    }
    normalize_template(&text.replace("\\n", " ").replace("\\t", " "))
}

/// Collapses whitespace and drops it around punctuation, so templates compare by content.
fn normalize_template(t: &str) -> String {
    let collapsed = t.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::with_capacity(collapsed.len());
    let punct = |c: char| ",;{}[]".contains(c);
    let chars: Vec<char> = collapsed.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == ' '
            && (i == 0 || punct(chars[i - 1]) || chars.get(i + 1).is_none_or(|&n| punct(n)))
        {
            continue;
        }
        out.push(c);
    }
    out
}

/// Finds the next inline asm statement: its start, and the offset just past `asm [volatile]`.
fn find_asm(s: &str) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let mut from = 0;
    while let Some(p) = s[from..].find("asm") {
        let start = from + p;
        let mut i = start + 3;
        let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        if (start > 0 && ident(b[start - 1])) || b.get(i).is_some_and(|&c| ident(c)) {
            from = i;
            continue;
        }
        while b.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        for kw in ["volatile", "__volatile__"] {
            if s[i..].starts_with(kw) && !b.get(i + kw.len()).is_some_and(|&c| ident(c)) {
                i += kw.len();
                break;
            }
        }
        let mut j = i;
        while b.get(j).is_some_and(u8::is_ascii_whitespace) {
            j += 1;
        }
        if b.get(j) == Some(&b'(') {
            return Some((start, i));
        }
        from = start + 3;
    }
    None
}

/// Replaces every `asm volatile(...);` statement in `src` with its `dk_ptx_*` call. Returns the
/// translated source and the declarations of the untranslated-PTX error functions it calls.
pub fn translate_ptx(src: &str, name: &str) -> Result<(String, String), String> {
    let mut out = String::with_capacity(src.len() + 4096);
    let mut decls = String::new();
    let mut untranslated = 0usize;
    let mut rest = src;
    while let Some((pos, body_start)) = find_asm(rest) {
        out.push_str(&rest[..pos]);
        let after = &rest[body_start..];
        let open = after.find('(').ok_or_else(|| format!("{name}: malformed asm statement"))?;
        if !after[..open].trim().is_empty() {
            return Err(format!("{name}: malformed asm statement"));
        }
        let b = after.as_bytes();
        let (mut depth, mut in_str, mut i) = (0i32, false, open);
        loop {
            let c = *b.get(i).ok_or_else(|| format!("{name}: unterminated asm statement"))?;
            if in_str {
                if c == b'\\' {
                    i += 1;
                } else if c == b'"' {
                    in_str = false;
                }
            } else if c == b'"' {
                in_str = true;
            } else if c == b'(' {
                depth += 1;
            } else if c == b')' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        let body = &after[open + 1..i];
        let sections = split_asm_sections(body);
        let template = template_text(sections[0]);
        let mut operands = Vec::new();
        for sec in sections.iter().skip(1).take(2) {
            operands.extend(parse_operands(sec)?);
        }
        let constraints = operands
            .iter()
            .map(|(c, _)| c.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let func = match PTX_TRANSLATIONS
            .iter()
            .find(|(t, c, _)| normalize_template(t) == template && *c == constraints)
        {
            Some((_, _, f)) => f.to_string(),
            None => {
                let f = format!("dk_ptx_untranslated_{untranslated}");
                untranslated += 1;
                let msg = format!("{template} ({constraints})").replace(['"', '\\'], "'");
                decls.push_str(&format!(
                    "__device__ __attribute__((error(\"PTX without a HIP translation in {name}: {msg}\"))) void {f}(...);\n"
                ));
                f
            }
        };
        let args = operands.iter().map(|(_, e)| e.as_str()).collect::<Vec<_>>().join(", ");
        // Keep the line count so compiler diagnostics still point at the CUDA source lines.
        let newlines = "\n".repeat(after[..i].matches('\n').count());
        out.push_str(&format!("{func}({args}{newlines})"));
        rest = &after[i + 1..];
    }
    out.push_str(rest);
    Ok((out, decls))
}

fn run(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("failed to run {what}: {e}"));
    if !out.status.success() {
        panic!(
            "{what} failed with {}:\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn newest_rocm_header_mtime(manifest: &Path) -> std::time::SystemTime {
    let mut newest = std::time::SystemTime::UNIX_EPOCH;
    for sub in ["rocm", "rocm/include", "cuda/ck", "cuda/ck/ops"] {
        if let Ok(rd) = std::fs::read_dir(manifest.join(sub)) {
            for ent in rd.flatten() {
                let p = ent.path();
                if matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("h" | "cuh" | "hpp")
                ) {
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
}

/// Builds the HIP kernel library when a HIP compiler is available. Returns false (and leaves the
/// CPU stubs in place) when none is found.
pub fn build() -> bool {
    for v in [
        "HIP_PATH",
        "ROCM_PATH",
        "DK_ROCM_ARCH",
        "DK_FORCE_NO_ROCM",
        "DK_HIP_JOBS",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    println!("cargo:rerun-if-changed=rocm");
    println!("cargo:rustc-check-cfg=cfg(dk_rocm_kernels)");
    if std::env::var("DK_FORCE_NO_ROCM").as_deref() == Ok("1") {
        return false;
    }
    let is_windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if is_windows != cfg!(windows) {
        println!("cargo:warning=HIP kernels are built only for the host OS; building dinkster-kernels with CPU stubs");
        return false;
    }
    let Some(root) = find_hip_root() else {
        println!("cargo:warning=HIP compiler not found (set ROCM_PATH or HIP_PATH); building dinkster-kernels with CPU stubs");
        return false;
    };
    let clang = hip_clang(&root).unwrap();
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let include = manifest.join("rocm/include");
    let archs = std::env::var("DK_ROCM_ARCH").unwrap_or_else(|_| DEFAULT_ARCHS.to_string());
    let obj_ext = if is_windows { "obj" } else { "o" };
    let hdr_mtime = newest_rocm_header_mtime(&manifest);
    let stamp_base = format!(
        "hip={};archs={archs};win={is_windows}",
        clang.display()
    );

    let mut objects = Vec::new();
    let mut jobs: Vec<HipJob> = Vec::new();
    for (stem, src) in SOURCES {
        let src_full = manifest.join(src);
        let text = std::fs::read_to_string(&src_full).unwrap_or_else(|e| panic!("read {src}: {e}"));
        let (translated, decls) = translate_ptx(&text, src).unwrap_or_else(|e| panic!("{e}"));
        let hip_src = out_dir.join(format!("{stem}.hip.cpp"));
        let path = src_full.display().to_string().replace('\\', "/");
        let rendered = format!("{decls}#line 1 \"{path}\"\n{translated}");
        if std::fs::read_to_string(&hip_src).ok().as_deref() != Some(rendered.as_str()) {
            std::fs::write(&hip_src, rendered).unwrap();
        }
        let obj = out_dir.join(format!("hip_{stem}.{obj_ext}"));
        let stamp_path = out_dir.join(format!("hip_{stem}.hip.stamp"));
        let src_dir = src_full.parent().unwrap().to_path_buf();
        let mut cmd = Command::new(&clang);
        cmd.args([
            "-x",
            "hip",
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-Wno-unused-variable",
            "-Wno-sign-compare",
            "-Wno-unknown-pragmas",
        ]);
        if !is_windows {
            cmd.arg("-fPIC");
        }
        cmd.arg(format!("-I{}", include.display()))
            // The translated copy lives in OUT_DIR, so the source's own directories are added for
            // its quoted includes.
            .arg(format!("-I{}", src_dir.display()))
            .arg(format!("-I{}", src_dir.parent().unwrap().display()))
            .args(["-include", "dk_rocm_kernel_prefix.h"])
            .args(["-include", "dk_cuda_compat.h"]);
        for a in archs.split([';', ',']).map(str::trim).filter(|a| !a.is_empty()) {
            cmd.arg(format!("--offload-arch={a}"));
        }
        cmd.arg("-c").arg(&hip_src).arg("-o").arg(&obj);
        objects.push(obj.clone());
        jobs.push((
            stem.to_string(),
            src_full,
            obj,
            stamp_path,
            stamp_base.clone(),
            cmd,
        ));
    }
    {
        let stem = "dk_hip_shim";
        let src_full = manifest.join("rocm/dk_hip_shim.cpp");
        let obj = out_dir.join(format!("hip_{stem}.{obj_ext}"));
        let stamp_path = out_dir.join(format!("hip_{stem}.hip.stamp"));
        let mut cmd = Command::new(&clang);
        cmd.args([
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-Wno-unused-parameter",
        ]);
        if !is_windows {
            cmd.args(["-fPIC", "-fvisibility=hidden"]);
        }
        cmd.arg(&src_full).arg("-c").arg("-o").arg(&obj);
        objects.push(obj.clone());
        jobs.push((
            stem.to_string(),
            src_full,
            obj,
            stamp_path,
            stamp_base.clone(),
            cmd,
        ));
    }

    let default_workers = super::choose_nvcc_parallelism(true).0;
    let num_workers = std::env::var("DK_HIP_JOBS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(default_workers)
        .min(jobs.len().max(1));

    let next_idx = AtomicUsize::new(0);
    let jobs_mutex: Vec<std::sync::Mutex<Option<HipJob>>> =
        jobs.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let next_ref = &next_idx;
            let jobs_ref = &jobs_mutex;
            handles.push(s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs_ref.len() {
                    break;
                }
                let Some((stem, src_full, obj, stamp_path, desired_stamp, mut cmd)) =
                    jobs_ref[idx].lock().unwrap().take()
                else {
                    continue;
                };
                let stamp_ok = std::fs::read_to_string(&stamp_path).ok().as_deref()
                    == Some(desired_stamp.as_str());
                if stamp_ok {
                    if let (Ok(om), Ok(sm)) = (
                        std::fs::metadata(&obj).and_then(|m| m.modified()),
                        std::fs::metadata(&src_full).and_then(|m| m.modified()),
                    ) {
                        if om >= sm.max(hdr_mtime) {
                            continue;
                        }
                    }
                }
                run(&mut cmd, &format!("HIP compile of {stem}"));
                std::fs::write(&stamp_path, &desired_stamp)
                    .expect("Failed to write HIP object stamp");
            }));
        }
        for h in handles {
            h.join().expect("HIP compile thread panicked");
        }
    });

    let lib = out_dir.join(if is_windows { "dk_kernels_hip.lib" } else { "libdk_kernels_hip.a" });
    let _ = std::fs::remove_file(&lib);
    let ar_name = if is_windows { "llvm-lib.exe" } else { "llvm-ar" };
    let ar = clang.with_file_name(ar_name);
    let mut cmd = Command::new(&ar);
    if is_windows {
        cmd.arg(format!("/OUT:{}", lib.display()));
    } else {
        cmd.arg("crs").arg(&lib);
    }
    cmd.args(&objects);
    run(&mut cmd, "archive of the HIP kernel library");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dk_kernels_hip");
    if !is_windows {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
    println!("cargo:rustc-cfg=dk_rocm_kernels");
    true
}
