// Compiles the GLSL compute shaders of one directory to SPIR-V at build time and writes a Rust
// file with one `Kernel` static per shader variant. Included by `build.rs` when the `vulkan`
// feature is on; `crates/dinkster-kernels/vulkan/shader_build.rs` is the same routine, and
// `crates/dinkster-kernels/vulkan/common.glsl` a copy of this directory's prelude.
//
// Every `*.comp` file is prefixed with `#version 460` and the `headers` in order. A file
// lists its variants in lines of the form
//     //! variant NAME KEY=VALUE KEY=VALUE
// and is compiled once per line with those preprocessor definitions; a file without variant
// lines is compiled once under its upper-cased stem.

#[allow(dead_code)]
fn compile_vulkan_shaders(
    dir: &std::path::Path,
    headers: &[std::path::PathBuf],
    out_file: &str,
    kernel_path: &str,
) {
    use glslang::{
        Compiler, CompilerOptions, ShaderInput, ShaderMessage, ShaderSource, ShaderStage,
        SourceLanguage, SpirvVersion, Target, VulkanVersion,
    };
    use std::fmt::Write as _;

    println!("cargo:rerun-if-changed={}", dir.display());
    let mut common = String::new();
    for h in headers {
        println!("cargo:rerun-if-changed={}", h.display());
        common += &std::fs::read_to_string(h).unwrap_or_else(|e| panic!("read {}: {e}", h.display()));
        common.push('\n');
    }
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "comp"))
        .collect();
    files.sort();
    let compiler = Compiler::acquire().expect("glslang compiler");
    let opts = CompilerOptions {
        source_language: SourceLanguage::GLSL,
        target: Target::Vulkan {
            version: VulkanVersion::Vulkan1_2,
            spirv_version: SpirvVersion::SPIRV1_5,
        },
        messages: ShaderMessage::DEFAULT,
        version_profile: None,
    };
    let mut out = String::new();
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let body = std::fs::read_to_string(&path).unwrap();
        let stem = path.file_stem().unwrap().to_string_lossy().to_uppercase();
        let mut variants: Vec<(String, Vec<(String, String)>)> = body
            .lines()
            .filter_map(|l| l.trim().strip_prefix("//! variant "))
            .map(|l| {
                let mut it = l.split_whitespace();
                let name = it.next().expect("variant name").to_string();
                let defs = it
                    .map(|kv| {
                        let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
                        (k.to_string(), v.to_string())
                    })
                    .collect();
                (name, defs)
            })
            .collect();
        if variants.is_empty() {
            variants.push((stem, Vec::new()));
        }
        let text = format!("#version 460\n{common}\n#line 1\n{body}");
        for (name, defs) in variants {
            let source = ShaderSource::from(text.clone());
            let def_refs: Vec<(&str, Option<&str>)> = defs
                .iter()
                .map(|(k, v)| (k.as_str(), Some(v.as_str())))
                .collect();
            let input = ShaderInput::new(
                &source,
                ShaderStage::Compute,
                &opts,
                Some(&def_refs[..]),
                None,
            )
            .unwrap_or_else(|e| panic!("{}: {name}: {e:?}", path.display()));
            let words = compiler
                .create_shader(input)
                .and_then(|s| s.compile())
                .unwrap_or_else(|e| panic!("{}: {name}: {e:?}", path.display()));
            writeln!(
                out,
                "pub static {name}: {kernel_path} = {kernel_path} {{ name: \"{name}\", spirv: &{words:?} }};"
            )
            .unwrap();
        }
    }
    let dest = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join(out_file);
    std::fs::write(dest, out).unwrap();
}
