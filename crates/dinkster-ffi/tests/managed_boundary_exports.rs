//! The Python bridge, read against the functions the runtime exports to it.
//!
//! Python reaches the runtime through `dk_*` functions it binds by name and describes by
//! hand. These rules read every Python file of the bridge and every Rust file of the
//! runtime's crates, so a file is covered from the commit that adds it: a binding names
//! a function the runtime has, describes as many arguments as the function takes, opens
//! weights only through a function that carries the call's admission, and fixes no size
//! of native memory on the Python side.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Where the bridge's Python files are, from the workspace root.
const BRIDGE: &str = "python/dinkster_runtime";
/// Where the runtime's crates are, from the workspace root.
const CRATES: &str = "crates";
/// The types an export takes when it carries the call's admission.
const ADMISSION_TYPES: &[&str] = &["grant: u64"];
/// What a parameter that names a weight file is called.
const PATH_NAMES: &[&str] = &[
    "ckpt",
    "checkpoint",
    "path",
    "file",
    "weights",
    "adapter",
    "lora",
    "model",
];

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Rust source with comments and the contents of string literals blanked, byte for byte.
fn rust_code(source: &str) -> String {
    let src = source.as_bytes();
    let mut out = src.to_vec();
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        let end = if rest.starts_with(b"//") {
            src[i..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(src.len(), |n| i + n)
        } else if rest.starts_with(b"/*") {
            let mut depth = 1;
            let mut j = i + 2;
            while j < src.len() && depth > 0 {
                if src[j..].starts_with(b"/*") {
                    depth += 1;
                    j += 2;
                } else if src[j..].starts_with(b"*/") {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            j
        } else if src[i] == b'"' {
            // A raw string closes at its quote and as many hashes as opened it.
            let hashes = src[..i].iter().rev().take_while(|&&b| b == b'#').count();
            let raw = i > hashes && src[i - hashes - 1] == b'r';
            let mut j = i + 1;
            while j < src.len() {
                if !raw && src[j] == b'\\' {
                    j += 2;
                    continue;
                }
                if src[j] == b'"' && (!raw || src[j + 1..].iter().take(hashes).all(|&b| b == b'#'))
                {
                    break;
                }
                j += 1;
            }
            for b in &mut out[i + 1..j.min(src.len())] {
                if *b != b'\n' {
                    *b = b' ';
                }
            }
            i = j + 1;
            continue;
        } else if src[i] == b'\'' && i + 2 < src.len() {
            // A character literal, as against a lifetime.
            let close = if src[i + 1] == b'\\' { i + 3 } else { i + 2 };
            i = if src.get(close) == Some(&b'\'') {
                close + 1
            } else {
                i + 1
            };
            continue;
        } else {
            i += 1;
            continue;
        };
        for b in &mut out[i..end] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
        i = end;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Python source with comments and triple-quoted text blanked, byte for byte. One-line
/// strings stay: bindings are written in them.
fn python_code(source: &str) -> String {
    let src = source.as_bytes();
    let mut out = src.to_vec();
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        let blank_to = if rest.starts_with(b"\"\"\"") || rest.starts_with(b"'''") {
            let quote = &src[i..i + 3];
            let mut j = i + 3;
            while j < src.len() && !src[j..].starts_with(quote) {
                j += 1;
            }
            (j + 3).min(src.len())
        } else if src[i] == b'#' {
            rest.iter()
                .position(|&b| b == b'\n')
                .map_or(src.len(), |n| i + n)
        } else if src[i] == b'"' || src[i] == b'\'' {
            let mut j = i + 1;
            while j < src.len() && src[j] != src[i] && src[j] != b'\n' {
                j += if src[j] == b'\\' { 2 } else { 1 };
            }
            i = j + 1;
            continue;
        } else {
            i += 1;
            continue;
        };
        for b in &mut out[i..blank_to] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
        i = blank_to;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn line_of(text: &str, offset: usize) -> usize {
    text.as_bytes()[..offset]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

fn skip_space(text: &[u8], mut at: usize) -> usize {
    while at < text.len() && text[at].is_ascii_whitespace() {
        at += 1;
    }
    at
}

/// The files under `dir` with extension `extension`, tests and build output left out.
fn files(dir: &Path, extension: &str, found: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            if !matches!(
                name.as_str(),
                "tests" | "benches" | "target" | "__pycache__"
            ) {
                files(&path, extension, found);
            }
        } else if path.extension().is_some_and(|e| e == extension) {
            found.push(path);
        }
    }
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The position after the bracket that closes the one at `open`, and the items between
/// them, split at commas outside any inner bracket.
fn bracketed(text: &str, open: usize) -> (Vec<&str>, usize) {
    let bytes = text.as_bytes();
    let (mut depth, mut start, mut items) = (0i32, open + 1, Vec::new());
    for at in open..bytes.len() {
        match bytes[at] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    items.push(text[start..at].trim());
                    items.retain(|item| !item.is_empty());
                    return (items, at + 1);
                }
            }
            b',' if depth == 1 => {
                items.push(text[start..at].trim());
                start = at + 1;
            }
            _ => {}
        }
    }
    (items, bytes.len())
}

/// A function the runtime exports, as its source declares it.
struct Export {
    parameters: Vec<String>,
    returns: String,
    file: String,
    line: usize,
}

/// What the runtime's crates say of the functions they export.
struct Runtime {
    /// Every `dk_*` name the crates' code spells. A name Python binds that is not among
    /// them is exported by nothing.
    names: BTreeSet<String>,
    /// The exports declared in full, by name. One a macro declares is not among them.
    exports: BTreeMap<String, Export>,
}

fn runtime(root: &Path) -> Runtime {
    let mut sources = Vec::new();
    files(&root.join(CRATES), "rs", &mut sources);
    let (mut names, mut exports) = (BTreeSet::new(), BTreeMap::new());
    for path in sources {
        let text = rust_code(&fs::read_to_string(&path).unwrap_or_default());
        let bytes = text.as_bytes();
        for (at, _) in text.match_indices("dk_") {
            if at > 0 && is_ident(bytes[at - 1]) {
                continue;
            }
            let end = (at..bytes.len())
                .find(|&k| !is_ident(bytes[k]))
                .unwrap_or(bytes.len());
            let name = &text[at..end];
            names.insert(name.to_string());
            // Declared in full: `extern "C" fn name(parameters) -> returns`, whose
            // string was blanked to its quotes.
            let declared = text[..at]
                .trim_end()
                .strip_suffix("fn")
                .and_then(|head| head.trim_end().strip_suffix('"'))
                .and_then(|head| head.rfind('"').map(|quote| head[..quote].trim_end()))
                .is_some_and(|head| head.ends_with("extern"));
            let open = skip_space(bytes, end);
            if !declared || bytes.get(open) != Some(&b'(') {
                continue;
            }
            let (parameters, close) = bracketed(&text, open);
            let body = (close..bytes.len())
                .find(|&k| bytes[k] == b'{' || bytes[k] == b';')
                .unwrap_or(close);
            exports.insert(
                name.to_string(),
                Export {
                    parameters: parameters
                        .iter()
                        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
                        .collect(),
                    returns: text[close..body].split_whitespace().collect(),
                    file: relative(root, &path),
                    line: line_of(&text, at),
                },
            );
        }
    }
    Runtime { names, exports }
}

impl Export {
    /// Whether the export can load a weight file: it takes the file's path, and either
    /// returns a handle or is given one to load on.
    fn opens_weights(&self) -> bool {
        let takes_path = self.parameters.iter().any(|parameter| {
            let (name, ty) = parameter.split_once(':').unwrap_or((parameter, ""));
            ty.contains("c_char") && PATH_NAMES.iter().any(|word| name.contains(word))
        });
        takes_path
            && (self.returns.contains("*mut")
                || self.parameters.iter().any(|p| p.contains("Handle")))
    }

    fn carries_admission(&self) -> bool {
        self.parameters
            .iter()
            .any(|p| ADMISSION_TYPES.iter().any(|ty| p.contains(ty)))
    }
}

/// A place where Python names a runtime function.
struct Binding {
    /// The name as written, with `*` where Python fills part of it in.
    name: String,
    file: String,
    line: usize,
    /// How many arguments Python says the function takes, where it says so in a list
    /// written out in full.
    arguments: Option<usize>,
}

/// A size of native memory fixed in Python.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FixedSize {
    file: String,
    line: usize,
    text: String,
}

struct Bridge {
    bindings: Vec<Binding>,
    sizes: Vec<FixedSize>,
}

/// The number of items in the list that opens at `open`, unless the list is built from
/// other lists.
fn listed(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(open) != Some(&b'[') {
        return None;
    }
    let (items, close) = bracketed(text, open);
    let next = (close..bytes.len())
        .find(|&k| bytes[k] == b'\n' || !bytes[k].is_ascii_whitespace())
        .map(|k| bytes[k]);
    let built = matches!(next, Some(b'+' | b'*')) || items.iter().any(|item| item.starts_with('*'));
    (!built).then_some(items.len())
}

/// Whether a line fixes a size in mebibytes or gibibytes: a whole number shifted by 20
/// or 30, or multiplied by 1024 twice or by a power of it.
fn fixes_a_size(line: &str) -> bool {
    let mut tokens: Vec<&str> = Vec::new();
    let bytes = line.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        if is_ident(bytes[at]) || bytes[at] == b'.' {
            while at < bytes.len() && (is_ident(bytes[at]) || bytes[at] == b'.') {
                at += 1;
            }
        } else if line[at..].starts_with("<<") || line[at..].starts_with("**") {
            at += 2;
        } else {
            at += 1;
        }
        let token = line[start..at].trim();
        if !token.is_empty() && token != "(" {
            tokens.push(token);
        }
    }
    let whole =
        |token: &str| !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit() || b == b'_');
    tokens.windows(3).enumerate().any(|(at, w)| {
        let after = tokens.get(at + 3..).unwrap_or(&[]);
        whole(w[0])
            && match (w[1], w[2]) {
                ("<<", "20" | "30") => true,
                ("*", "1024") => matches!(after, ["*", "1024", ..] | ["**", "2" | "3", ..]),
                _ => false,
            }
    })
}

fn bridge(root: &Path) -> Bridge {
    let mut sources = Vec::new();
    files(&root.join(BRIDGE), "py", &mut sources);
    let (mut bindings, mut sizes) = (Vec::new(), Vec::new());
    for path in sources {
        let text = python_code(&fs::read_to_string(&path).unwrap_or_default());
        let bytes = text.as_bytes();
        let file = relative(root, &path);
        for (at, _) in text.match_indices("dk_") {
            if at > 0 && is_ident(bytes[at - 1]) {
                continue;
            }
            // A part Python fills in is written `{...}` inside the name.
            let (mut end, mut name) = (at, String::new());
            while end < bytes.len() {
                if is_ident(bytes[end]) {
                    name.push(bytes[end] as char);
                    end += 1;
                } else if bytes[end] == b'{' {
                    let Some(close) = text[end..].find('}') else {
                        break;
                    };
                    name.push('*');
                    end += close + 1;
                } else {
                    break;
                }
            }
            if name.ends_with('_') || name.ends_with('*') {
                // The start of a name that is finished elsewhere says nothing to check.
                continue;
            }
            let arguments = if text[end..].starts_with(".argtypes") {
                let equals = skip_space(bytes, end + ".argtypes".len());
                (bytes.get(equals) == Some(&b'='))
                    .then(|| listed(&text, skip_space(bytes, equals + 1)))
                    .flatten()
            } else if matches!(bytes.get(end), Some(b'"' | b'\'')) {
                // A table entry: `"name": ([argument types], result type)`.
                let colon = skip_space(bytes, end + 1);
                let open = skip_space(bytes, colon + 1);
                (bytes.get(colon) == Some(&b':') && bytes.get(open) == Some(&b'('))
                    .then(|| listed(&text, skip_space(bytes, open + 1)))
                    .flatten()
            } else {
                None
            };
            bindings.push(Binding {
                name,
                file: file.clone(),
                line: line_of(&text, at),
                arguments,
            });
        }
        for (number, line) in text.lines().enumerate() {
            // A buffer Python allocates for itself is not native memory.
            let pythons_own = line.contains("bytearray(") || line.contains(".read(");
            if fixes_a_size(line) && !pythons_own {
                sizes.push(FixedSize {
                    file: file.clone(),
                    line: number + 1,
                    text: line.trim().to_string(),
                });
            }
        }
    }
    Bridge { bindings, sizes }
}

/// Whether `name`, which may hold `*`, is a name the runtime spells.
fn exported(runtime: &Runtime, name: &str) -> bool {
    match name.split_once('*') {
        None => runtime.names.contains(name),
        Some((head, tail)) => runtime.names.iter().any(|known| {
            known.len() > head.len() + tail.len()
                && known.starts_with(head)
                && known.ends_with(tail)
        }),
    }
}

/// Names Python binds that no crate of the runtime spells.
fn unexported(runtime: &Runtime, bridge: &Bridge) -> Vec<String> {
    let mut missing: Vec<String> = bridge
        .bindings
        .iter()
        .filter(|binding| !exported(runtime, &binding.name))
        .map(|b| {
            format!(
                "{}:{} binds {}, which the runtime does not export",
                b.file, b.line, b.name
            )
        })
        .collect();
    missing.sort();
    missing
}

/// Bindings that describe another number of arguments than the export takes.
fn miscounted(runtime: &Runtime, bridge: &Bridge) -> Vec<String> {
    let mut wrong = Vec::new();
    for binding in &bridge.bindings {
        let (Some(said), Some(export)) = (binding.arguments, runtime.exports.get(&binding.name))
        else {
            continue;
        };
        if said != export.parameters.len() {
            wrong.push(format!(
                "{}:{} gives {} {said} arguments; {}:{} takes {}",
                binding.file,
                binding.line,
                binding.name,
                export.file,
                export.line,
                export.parameters.len()
            ));
        }
    }
    wrong.sort();
    wrong
}

/// Exports Python binds that open weights without the call's admission.
fn unadmitted(runtime: &Runtime, bridge: &Bridge) -> Vec<String> {
    let mut open: BTreeMap<&str, &Binding> = BTreeMap::new();
    for binding in &bridge.bindings {
        open.entry(&binding.name).or_insert(binding);
    }
    open.into_iter()
        .filter_map(|(name, binding)| {
            let export = runtime.exports.get(name)?;
            (export.opens_weights() && !export.carries_admission()).then(|| {
                format!(
                    "{}:{} binds {name}, which opens weights at {}:{} without an admission",
                    binding.file, binding.line, export.file, export.line
                )
            })
        })
        .collect()
}

/// What a managed call loads in place of an export that opens weights with no grant, as
/// `crates/dinkster-ffi/tests/support/ungranted.rs` lists it.
#[derive(Debug, PartialEq, Eq)]
enum Form {
    /// The named export loads the same stage under the call's grant.
    Managed(String),
    /// An older way into a family whose stages a managed call loads otherwise, or a
    /// family no managed call loads.
    Legacy,
}

/// The list of `ungranted.rs`, read as text: each export that opens weights with no grant.
fn loads_without_a_grant(list: &str) -> BTreeMap<String, Form> {
    let start = list
        .find("const LOADS_WITHOUT_A_GRANT")
        .expect("the list of loads without a grant");
    let table = &list[start..];
    let table = &table[..table.find("];").expect("the list ends")];
    // Each quoted `dk_` name opens an entry, except one inside `Export(..)`, which is the
    // managed form of the entry before it.
    let mut forms: Vec<(String, Option<Form>)> = Vec::new();
    let mut rest = table;
    while let Some(at) = rest.find("\"dk_") {
        let name = &rest[at + 1..];
        let name = &name[..name.find('"').expect("a name ends")];
        let between = &rest[..at];
        if between.trim_end().ends_with("Export(") {
            let entry = forms.last_mut().expect("a managed form follows its entry");
            entry.1 = Some(Form::Managed(name.to_string()));
        } else {
            if let Some((earlier, form)) = forms.last_mut() {
                if form.is_none() {
                    assert!(
                        between.contains("NewerStages") || between.contains("Unported"),
                        "{earlier} is listed as neither managed nor legacy"
                    );
                    *form = Some(Form::Legacy);
                }
            }
            forms.push((name.to_string(), None));
        }
        rest = &rest[at + 1 + name.len()..];
    }
    if let Some((last, form)) = forms.last_mut() {
        if form.is_none() {
            assert!(
                rest.contains("NewerStages") || rest.contains("Unported"),
                "{last} is listed as neither managed nor legacy"
            );
            *form = Some(Form::Legacy);
        }
    }
    forms
        .into_iter()
        .map(|(name, form)| (name, form.expect("every entry was sorted")))
        .collect()
}

/// Whether Python binds `managed`, the managed form of `direct`. It does when it writes
/// the name out. A name it builds, written here with `*` for the part it fills in, binds
/// `managed` only when the two exports differ by the word alone, so that the part filled
/// in for one is the part filled in for the other: `dk_<stage>_create` beside
/// `dk_managed_<stage>_create`.
fn binds_the_managed_form(bound: &BTreeSet<String>, direct: &str, managed: &str) -> bool {
    if bound.contains(managed) {
        return true;
    }
    let same_stage = direct
        .strip_prefix("dk_")
        .is_some_and(|stage| managed.strip_prefix("dk_managed_") == Some(stage));
    same_stage
        && bound.iter().any(|name| {
            name.split_once('*').is_some_and(|(head, tail)| {
                head.starts_with("dk_managed_")
                    && managed.len() > head.len() + tail.len()
                    && managed.starts_with(head)
                    && managed.ends_with(tail)
            })
        })
}

/// What is wrong with the exports Python binds that open weights with no grant. `bound`
/// is every name Python binds, and `unadmitted` those among them that the signatures show
/// to open weights without an admission. One the list does not name is judged by nothing.
/// One whose stage a managed call loads has to be bound beside its managed form, or a
/// managed call could only load that stage without a grant.
fn unpaired(
    forms: &BTreeMap<String, Form>,
    bound: &BTreeSet<String>,
    unadmitted: &BTreeSet<String>,
) -> Vec<String> {
    let mut wrong: Vec<String> = unadmitted
        .iter()
        .filter(|name| !forms.contains_key(*name))
        .map(|name| format!("{name} opens weights with no grant and the list does not name it"))
        .collect();
    for name in bound {
        if let Some(Form::Managed(managed)) = forms.get(name) {
            if !binds_the_managed_form(bound, name, managed) {
                wrong.push(format!(
                    "{name} is bound and {managed}, which loads the same stage under a \
                     grant, is not"
                ));
            }
        }
    }
    wrong.sort();
    wrong
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn listing(findings: &[String]) -> String {
    format!("{} found:\n{}", findings.len(), findings.join("\n"))
}

#[test]
fn the_census_reads_the_bridge_and_the_exports_it_judges_it_by() {
    let (runtime, bridge) = (runtime(&workspace()), bridge(&workspace()));
    // Exports declared in full, declared by a macro, and bound in each of Python's ways.
    for name in [
        "dk_host_admit",
        "dk_backend_create",
        "dk_flux_sampler_create",
    ] {
        assert!(
            runtime.exports.contains_key(name),
            "{name} is not read as an export"
        );
        assert!(
            bridge
                .bindings
                .iter()
                .any(|b| b.name == name && b.arguments.is_some()),
            "no binding of {name} with its arguments is read"
        );
    }
    assert_eq!(runtime.exports["dk_backend_create"].parameters.len(), 1);
    assert!(!runtime.exports["dk_backend_create"].opens_weights());
    assert!(runtime.exports["dk_flux_sampler_create"].opens_weights());
    assert!(bridge.bindings.iter().any(|b| b.name.contains('*')));
    let described = bridge
        .bindings
        .iter()
        .filter(|b| b.arguments.is_some())
        .count();
    assert!(
        runtime.exports.len() > 100 && described > 100,
        "{} exports and {described} described bindings read",
        runtime.exports.len()
    );
}

#[test]
fn python_binds_only_functions_the_runtime_exports() {
    let findings = unexported(&runtime(&workspace()), &bridge(&workspace()));
    assert!(findings.is_empty(), "{}", listing(&findings));
}

#[test]
fn python_describes_as_many_arguments_as_each_export_takes() {
    let findings = miscounted(&runtime(&workspace()), &bridge(&workspace()));
    assert!(findings.is_empty(), "{}", listing(&findings));
}

#[test]
fn python_opens_weights_only_through_exports_that_carry_the_calls_admission() {
    let findings = unadmitted(&runtime(&workspace()), &bridge(&workspace()));
    assert!(findings.is_empty(), "{}", listing(&findings));
}

/// The diagnostic above counts every binding that opens weights with no grant. This is
/// the rule a managed worker depends on: each such binding is named in the list the
/// runtime's own tests call one by one, and where a managed call loads the same stage,
/// Python binds the managed export as well. Bindings of older entries and of families
/// that are not ported are legacy and are not failures here.
#[test]
fn python_binds_the_managed_form_of_every_stage_it_can_load_without_a_grant() {
    let root = workspace();
    let list = root.join("crates/dinkster-ffi/tests/support/ungranted.rs");
    let forms = loads_without_a_grant(
        &fs::read_to_string(&list)
            .unwrap_or_else(|error| panic!("{} cannot be read: {error}", list.display())),
    );
    let (runtime, bridge) = (runtime(&root), bridge(&root));
    let bound: BTreeSet<String> = bridge.bindings.iter().map(|b| b.name.clone()).collect();
    let unadmitted: BTreeSet<String> = bound
        .iter()
        .filter(|name| {
            runtime
                .exports
                .get(*name)
                .is_some_and(|export| export.opens_weights() && !export.carries_admission())
        })
        .cloned()
        .collect();
    // The list and the bridge were read: Python binds stages of both kinds.
    let of_kind = |managed: bool| {
        bound
            .iter()
            .filter(|name| {
                forms
                    .get(*name)
                    .is_some_and(|form| matches!(form, Form::Managed(_)) == managed)
            })
            .count()
    };
    assert!(of_kind(true) > 0 && of_kind(false) > 0, "{forms:?}");
    let findings = unpaired(&forms, &bound, &unadmitted);
    assert!(findings.is_empty(), "{}", listing(&findings));
}

#[test]
fn a_binding_without_its_managed_form_or_outside_the_list_is_reported() {
    let forms = loads_without_a_grant(
        r#"
pub const LOADS_WITHOUT_A_GRANT: &[(&str, ManagedForm)] = &[
    ("dk_stage_create", Export("dk_managed_stage_create")),
    (
        "dk_other_stage_create",
        Export("dk_managed_other_stage_create"),
    ),
    ("dk_old_entry_create", NewerStages),
    ("dk_old_family_create", Unported),
];
pub const AFTER: &[&str] = &["dk_not_in_the_list"];
"#,
    );
    assert_eq!(forms.len(), 4, "{forms:?}");
    assert_eq!(
        forms["dk_other_stage_create"],
        Form::Managed("dk_managed_other_stage_create".into())
    );
    assert_eq!(forms["dk_old_entry_create"], Form::Legacy);
    let names = |names: &[&str]| -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    };
    // Both forms written out, and legacy entries bound alone.
    let direct = names(&[
        "dk_stage_create",
        "dk_old_entry_create",
        "dk_old_family_create",
    ]);
    let mut bound = direct.clone();
    bound.insert("dk_managed_stage_create".to_string());
    assert_eq!(unpaired(&forms, &bound, &direct), Vec::<String>::new());
    // A stage bound without its managed form, and a load the list does not name.
    let bound = names(&["dk_other_stage_create", "dk_new_family_create"]);
    let wrong = [
        "dk_new_family_create opens weights with no grant and the list does not name it",
        "dk_other_stage_create is bound and dk_managed_other_stage_create, which loads \
         the same stage under a grant, is not",
    ];
    assert_eq!(unpaired(&forms, &bound, &bound), wrong);
    // A name Python builds binds the managed form of the same stage, and of no other.
    let built = |pattern: &str| {
        let mut with_pattern = bound.clone();
        with_pattern.insert(pattern.to_string());
        unpaired(&forms, &with_pattern, &bound)
    };
    assert_eq!(built("dk_managed_*_create"), wrong[..1]);
    assert_eq!(built("dk_*_create"), wrong);
    let renamed = loads_without_a_grant(
        r#"const LOADS_WITHOUT_A_GRANT: &[(&str, ManagedForm)] = &[
    ("dk_other_stage_create", Export("dk_managed_sampler_create")),
    ("dk_new_family_create", Unported),
];"#,
    );
    let mut with_pattern = bound.clone();
    with_pattern.insert("dk_managed_*_create".to_string());
    assert_eq!(
        unpaired(&renamed, &with_pattern, &bound),
        [
            "dk_other_stage_create is bound and dk_managed_sampler_create, which loads the \
          same stage under a grant, is not"
        ]
    );
}

/// The function of the bridge that loads a stage by name, and the export it looks up for
/// each kind of caller: `_load(lib, "stage", grant, ...)` calls `dk_<stage>_create` for a
/// caller with no grant and `dk_managed_<stage>_create` under one. The names are put
/// together when it runs, so the rule about bindings reads neither.
const STAGE_LOADER: &str = "_load(";
const STAGE_LOADS: [(&str, &str); 2] = [
    ("dk_", "a caller with no grant"),
    ("dk_managed_", "a call under a grant"),
];

/// The stages `code`, the Python of one file with its comments blanked, loads by name:
/// each with its line, or `None` for a load whose stage is not written out.
fn stages_loaded_by_name(code: &str) -> Vec<(Option<&str>, usize)> {
    let bytes = code.as_bytes();
    let mut stages = Vec::new();
    for (at, _) in code.match_indices(STAGE_LOADER) {
        let defined = code[..at].trim_end().ends_with("def");
        if defined || (at > 0 && (is_ident(bytes[at - 1]) || bytes[at - 1] == b'.')) {
            continue;
        }
        let (arguments, _) = bracketed(code, at + STAGE_LOADER.len() - 1);
        let stage = arguments.get(1).map(|argument| argument.trim());
        let written = stage.and_then(|stage| {
            let name = stage.strip_prefix('"')?.strip_suffix('"')?;
            (!name.is_empty() && name.bytes().all(is_ident)).then_some(name)
        });
        stages.push((written, line_of(code, at)));
    }
    stages
}

/// Stage loads Python can ask for that the runtime does not export, and loads whose
/// stage cannot be read. A stage in `under_a_grant_alone` has no load for a caller with
/// no grant, by the list that says so.
fn stage_loads_never_exported(
    root: &Path,
    runtime: &Runtime,
    under_a_grant_alone: &BTreeSet<String>,
) -> Vec<String> {
    let mut sources = Vec::new();
    files(&root.join(BRIDGE), "py", &mut sources);
    sources.sort();
    let mut findings = Vec::new();
    for path in sources {
        let code = python_code(&fs::read_to_string(&path).unwrap_or_default());
        let file = relative(root, &path);
        for (stage, line) in stages_loaded_by_name(&code) {
            let Some(stage) = stage else {
                findings.push(format!(
                    "{file}:{line} loads a stage whose name is not written out"
                ));
                continue;
            };
            for (prefix, caller) in STAGE_LOADS {
                let name = format!("{prefix}{stage}_create");
                let listed = prefix == "dk_" && under_a_grant_alone.contains(stage);
                if !runtime.exports.contains_key(&name) && !listed {
                    findings.push(format!(
                        "{file}:{line} loads {stage} with {name} for {caller}, which the runtime does not export"
                    ));
                }
            }
        }
    }
    findings
}

/// The stages `tests/support/ungranted.rs` lists as loading under a grant alone, by the
/// name Python loads each with.
fn stages_under_a_grant_alone(list: &str) -> BTreeSet<String> {
    let Some(start) = list.find("const LOADS_UNDER_A_GRANT_ALONE") else {
        return BTreeSet::new();
    };
    let table = &list[start..];
    let table = &table[..table.find("];").expect("the list ends")];
    table
        .match_indices("\"dk_managed_")
        .filter_map(|(at, _)| {
            let name = &table[at + "\"dk_managed_".len()..];
            name[..name.find('"')?]
                .strip_suffix("_create")
                .map(str::to_string)
        })
        .collect()
}

fn listed_under_a_grant_alone(root: &Path) -> BTreeSet<String> {
    let list = root.join("crates/dinkster-ffi/tests/support/ungranted.rs");
    stages_under_a_grant_alone(
        &fs::read_to_string(&list)
            .unwrap_or_else(|error| panic!("{} cannot be read: {error}", list.display())),
    )
}

/// The stages the bridge loads by name, with a written-out name.
fn stages_read(root: &Path) -> BTreeSet<String> {
    let mut sources = Vec::new();
    files(&root.join(BRIDGE), "py", &mut sources);
    sources
        .iter()
        .flat_map(|path| {
            let code = python_code(&fs::read_to_string(path).unwrap_or_default());
            stages_loaded_by_name(&code)
                .into_iter()
                .filter_map(|(stage, _)| stage.map(str::to_string))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A stage Python loads by name is loaded by either kind of caller: the helper every
/// family's handle shares passes a direct caller's `None` straight through. So both
/// exports exist for every stage loaded that way, unless the shared list says the stage
/// loads under a grant alone, and then the bridge has to refuse a caller with no grant
/// itself (the test below calls it). A diagnostic: it reads names.
#[test]
fn every_stage_python_loads_by_name_has_both_exports_or_is_listed_as_under_a_grant_alone() {
    let root = workspace();
    let runtime = runtime(&root);
    let read = stages_read(&root);
    for stage in ["flux_sampler", "vae_engine", "qwen3vl_encoder"] {
        assert!(read.contains(stage), "{stage} is not among {read:?}");
    }
    let alone = listed_under_a_grant_alone(&root);
    // A stage is listed as loading under a grant alone only while that is so.
    for stage in &alone {
        assert!(
            !runtime.exports.contains_key(&format!("dk_{stage}_create")),
            "{stage} is listed as loading under a grant alone and has a load without one"
        );
    }
    let findings = stage_loads_never_exported(&root, &runtime, &alone);
    assert!(findings.is_empty(), "{}", listing(&findings));
}

/// What the bridge does with one load: `python3` constructs the handle of each stage
/// below over a library that records every name looked up on it and has none of them.
/// One line a load: the stage, the class of its handle, whether it was given a grant,
/// the names looked up, and what was raised.
const LOADS_OVER_A_RECORDING_LIBRARY: &str = r#"
import sys
from types import SimpleNamespace

import dinkster_runtime.qwen_image as qwen_image
import dinkster_runtime.wan as wan

looked = []


class Library:
    def __getattr__(self, name):
        looked.append(name)
        raise AttributeError(f"undefined symbol: {name}")


for module in (qwen_image, wan):
    module._ffi = lambda: Library()
backend = SimpleNamespace(_handle=1)
loads = {
    "qwen_image_text_encoder": (
        qwen_image.DinksterQwenImageTextEncoder,
        lambda made, grant: made(backend, "w.safetensors", grant=grant),
    ),
    "qwen_image_sampler": (
        qwen_image.DinksterQwenImageSampler,
        lambda made, grant: made("w.safetensors", backends=(backend,), grant=grant),
    ),
    "wan_text_encoder": (
        wan.DinksterWanTextEncoder,
        lambda made, grant: made(backend, "w.safetensors", grant=grant),
    ),
}
for stage, (made, load) in loads.items():
    for grant in (None, SimpleNamespace(number=7)):
        looked.clear()
        try:
            load(made, grant)
            said = "loaded"
        except Exception as error:
            said = f"{type(error).__name__}: {error}"
        granted = "no grant" if grant is None else "a grant"
        fields = [stage, made.__name__, granted, ",".join(looked), " ".join(said.split())]
        print("\t".join(fields))
"#;

/// The lines `LOADS_OVER_A_RECORDING_LIBRARY` prints for the bridge under `root`.
fn loads_over_a_recording_library(root: &Path) -> Vec<[String; 5]> {
    let python = std::process::Command::new("python3")
        .args(["-c", LOADS_OVER_A_RECORDING_LIBRARY])
        .env("PYTHONPATH", root.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("python3 runs the bridge");
    assert!(
        python.status.success(),
        "{}",
        String::from_utf8_lossy(&python.stderr)
    );
    String::from_utf8_lossy(&python.stdout)
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 5, "{line}");
            [fields[0], fields[1], fields[2], fields[3], fields[4]].map(String::from)
        })
        .collect()
}

/// Ruled on issue 2374: a stage that loads under a grant alone refuses a caller with no
/// grant by name, before any export is looked up for it. The bridge is run, not read:
/// with no grant each such stage raises a `RuntimeError` that names the class the
/// caller constructed and the grant it lacks, and looks up nothing. A lookup of an
/// export that does not exist would end in an `AttributeError` naming a symbol instead. Under a grant the same handle goes on to its managed load, and a
/// stage that has a load without a grant goes on to that one, so the refusal is of this
/// caller and no other. Every stage the list names is called here.
#[test]
fn a_stage_that_loads_under_a_grant_alone_refuses_a_caller_with_no_grant_by_name() {
    let root = workspace();
    let loads = loads_over_a_recording_library(&root);
    let said = |stage: &str, granted: &str| -> (String, String, String) {
        let load = loads
            .iter()
            .find(|load| load[0] == stage && load[2] == granted)
            .unwrap_or_else(|| panic!("{stage} with {granted} was not called"));
        (load[3].clone(), load[4].clone(), load[1].clone())
    };
    // The recording library is what the bridge reaches: a load goes as far as the
    // export it would call.
    assert_eq!(
        said("wan_text_encoder", "no grant").0,
        "dk_wan_text_encoder_create"
    );
    assert_eq!(
        said("wan_text_encoder", "a grant").0,
        "dk_managed_wan_text_encoder_create"
    );
    let alone = listed_under_a_grant_alone(&root);
    assert!(
        !alone.is_empty(),
        "no stage is listed as under a grant alone"
    );
    let mut findings = Vec::new();
    for stage in &alone {
        assert_eq!(
            said(stage, "a grant").0,
            format!("dk_managed_{stage}_create"),
            "{stage} under a grant"
        );
        let (looked_up, raised, class) = said(stage, "no grant");
        if !looked_up.is_empty() {
            findings.push(format!(
                "{stage} looked up {looked_up} for a caller with no grant"
            ));
        }
        if !(raised.starts_with("RuntimeError: ") && raised.contains("grant")) {
            findings.push(format!(
                "{stage} did not refuse a caller with no grant by name: {raised}"
            ));
        } else if !raised.contains(&class) {
            findings.push(format!(
                "{stage} refused a caller with no grant without naming {class}: {raised}"
            ));
        }
    }
    assert!(findings.is_empty(), "{}", listing(&findings));
}

#[test]
fn a_stage_loaded_by_a_name_the_runtime_lacks_for_one_caller_is_reported() {
    let tree = Tree::new(
        "stage-loads",
        r#"
def _load(lib, stage, grant, *args):
    name = f"dk_{stage}_create" if grant is None else f"dk_managed_{stage}_create"
    return getattr(lib, name)(*args)

class Both:
    def __init__(self, lib, grant, path):
        self._handle = _load(
            lib, "new_family", grant, path
        )

class GrantOnly:
    def __init__(self, lib, grant, path):
        self._handle = _load(lib, "new_stage", grant, path)

class Unread:
    def __init__(self, lib, grant, path):
        self._handle = _load(lib, self.stage, grant, path)
        self.other = self.cache._load(lib, "elsewhere", grant)
"#,
        r#"
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_create(be: *mut DkBackendHandle, checkpoint: *const c_char) -> *mut DkNewFamilyHandle {
        std::ptr::null_mut()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_managed_new_family_create(grant: u64, be: *mut DkBackendHandle, checkpoint: *const c_char) -> *mut DkNewFamilyHandle {
        std::ptr::null_mut()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_managed_new_stage_create(grant: u64, be: *mut DkBackendHandle, checkpoint: *const c_char) -> *mut DkNewFamilyHandle {
        std::ptr::null_mut()
    }
"#,
    );
    let runtime = runtime(&tree.0);
    let unread =
        "python/dinkster_runtime/new_family.py:18 loads a stage whose name is not written out";
    assert_eq!(
        stage_loads_never_exported(&tree.0, &runtime, &BTreeSet::new()),
        [
            "python/dinkster_runtime/new_family.py:14 loads new_stage with dk_new_stage_create for a caller with no grant, which the runtime does not export",
            unread,
        ]
    );
    // Listed as loading under a grant alone, the stage needs no load without one. A
    // stage listed that way and missing its managed load is still reported.
    let alone = stages_under_a_grant_alone(
        r#"
pub const LOADS_UNDER_A_GRANT_ALONE: &[&str] =
    &["dk_managed_new_stage_create", "dk_managed_ghost_create"];
pub const AFTER: &[&str] = &["dk_managed_not_in_the_list_create"];
"#,
    );
    assert_eq!(alone.iter().collect::<Vec<_>>(), ["ghost", "new_stage"]);
    assert_eq!(
        stage_loads_never_exported(&tree.0, &runtime, &alone),
        [unread]
    );
}

#[test]
fn python_fixes_no_size_of_native_memory() {
    let findings: Vec<String> = bridge(&workspace())
        .sizes
        .iter()
        .map(|size| format!("{}:{} {}", size.file, size.line, size.text))
        .collect();
    assert!(findings.is_empty(), "{}", listing(&findings));
}

/// Where `code`, the Python of `file` with its comments blanked, parks an engine only
/// when it is not parked: an `if` or `elif` that names `is_parked` and calls
/// `park_to_host` on its own line or in its block.
fn parks_only_an_engine_that_is_not_parked(file: &str, code: &str) -> Vec<String> {
    let lines: Vec<&str> = code.lines().collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    let mut found = Vec::new();
    for (at, line) in lines.iter().enumerate() {
        let head = line.trim();
        let asks =
            (head.starts_with("if ") || head.starts_with("elif ")) && head.contains("is_parked");
        if !asks {
            continue;
        }
        let on_its_line = head
            .rsplit_once(':')
            .is_some_and(|(_, rest)| rest.contains("park_to_host("));
        let in_its_block = lines[at + 1..]
            .iter()
            .take_while(|next| next.trim().is_empty() || indent(next) > indent(line))
            .any(|next| next.contains("park_to_host("));
        if on_its_line || in_its_block {
            found.push(format!(
                "{file}:{} parks an engine only where `{}`",
                at + 1,
                head.trim_end_matches(':')
            ));
        }
    }
    found
}

/// A park can leave weights on a device beside an open managed call, and the next park
/// has to take them off, so Python asks a parked engine to park too. A diagnostic that
/// no file of the bridge passes a parked engine by; the controls are below it.
#[test]
fn python_asks_a_parked_engine_to_park_too() {
    let root = workspace();
    let mut sources = Vec::new();
    files(&root.join(BRIDGE), "py", &mut sources);
    let (mut parks, mut findings) = (0, Vec::new());
    for path in sources {
        let code = python_code(&fs::read_to_string(&path).unwrap_or_default());
        parks += code.matches("park_to_host(").count();
        findings.extend(parks_only_an_engine_that_is_not_parked(
            &relative(&root, &path),
            &code,
        ));
    }
    assert!(parks > 0, "the rule read no park in {BRIDGE}");
    assert!(findings.is_empty(), "{}", listing(&findings));

    let file = "python/dinkster_runtime/new_family.py";
    let python = python_code(
        r#"
def make_room(engine, device):
    if hasattr(engine, "park_to_host") and not getattr(engine, "is_parked", True):
        engine.park_to_host()
        read_free_memory_again(device)

def make_room_too(engine):
    if not engine.is_parked: engine.park_to_host()

def make_room_asking_again(engine, device):
    # if not engine.is_parked: engine.park_to_host()
    if hasattr(engine, "park_to_host") and engine.park_to_host() > 0:
        read_free_memory_again(device)

def run(engine):
    if engine.is_parked:
        engine.resume_on_gpu()
    return engine.forward()

def give_back(engine, asked):
    if 0 < asked and not getattr(engine, "is_parked", False):
        freed = engine.backend.reclaim_vram(asked)
    else:
        freed = 0
    return freed + engine.park_to_host()
"#,
    );
    assert_eq!(
        parks_only_an_engine_that_is_not_parked(file, &python),
        [
            format!("{file}:3 parks an engine only where `if hasattr(engine, \"park_to_host\") and not getattr(engine, \"is_parked\", True)`"),
            format!("{file}:8 parks an engine only where `if not engine.is_parked: engine.park_to_host()`"),
        ]
    );
}

/// A workspace of its own under the system's temporary directory, removed when dropped.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str, python: &str, rust: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "managed-boundary-exports-{}-{name}",
            std::process::id()
        ));
        fs::create_dir_all(root.join(BRIDGE)).unwrap();
        fs::create_dir_all(root.join(CRATES).join("new-family/src")).unwrap();
        fs::write(root.join(BRIDGE).join("new_family.py"), python).unwrap();
        fs::write(root.join(CRATES).join("new-family/src/lib.rs"), rust).unwrap();
        Self(root)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const NEW_EXPORTS: &str = r#"
    /// dk_new_family_in_a_comment is exported by nothing.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_create(
        grant: u64,
        backends: *const *mut DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
    ) -> *mut DkNewFamilyHandle {
        std::ptr::null_mut()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_open(be: *mut DkBackendHandle, ckpt_path: *const c_char) -> *mut DkNewFamilyHandle {
        std::ptr::null_mut()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_rows(h: *const DkNewFamilyHandle) -> usize { 0 }
    impl_park_ffi!(DkNewFamilyHandle, dk_new_family_park);
"#;

#[test]
fn a_conforming_binding_in_a_new_file_passes_every_rule() {
    let tree = Tree::new(
        "conforming",
        r#"
def bind(lib, handle, path, size):
    """Binds dk_new_family_in_a_docstring, which is no function."""
    lib.dk_new_family_create.argtypes = [
        handle,
        ctypes.POINTER(handle),
        size,
        path,  # dk_new_family_in_a_comment
    ]
    table = {"dk_new_family_rows": ([handle], size)}
    park = getattr(lib, f"dk_new_{family}_park")
    megabytes = lib.dk_new_family_rows(h) / 2**20
    budget_bytes = int(budget_gib * (1024**3))
"#,
        NEW_EXPORTS,
    );
    let (runtime, bridge) = (runtime(&tree.0), bridge(&tree.0));
    assert_eq!(runtime.exports.len(), 3);
    assert_eq!(bridge.bindings.len(), 4);
    assert_eq!(
        bridge
            .bindings
            .iter()
            .map(|b| b.arguments)
            .collect::<Vec<_>>(),
        [Some(4), Some(1), None, None]
    );
    assert_eq!(unexported(&runtime, &bridge), [""; 0]);
    assert_eq!(miscounted(&runtime, &bridge), [""; 0]);
    assert_eq!(unadmitted(&runtime, &bridge), [""; 0]);
    assert_eq!(bridge.sizes, []);
}

#[test]
fn a_new_file_that_binds_past_the_rules_is_reported_rule_by_rule() {
    let tree = Tree::new(
        "bypassing",
        r#"
def bind(lib, handle, path, size):
    lib.dk_new_family_create.argtypes = [handle, path]
    lib.dk_new_family_open.argtypes = [handle, path]
    lib.dk_new_family_reserve.argtypes = [handle, size]
    gone = getattr(lib, f"dk_new_{family}_unpark")
    headroom = 256 << 20
    floor = max(need * 2, 2 * 1024 * 1024)
    cap = 4 * 1024**3
"#,
        NEW_EXPORTS,
    );
    let (runtime, bridge) = (runtime(&tree.0), bridge(&tree.0));
    assert_eq!(
        unexported(&runtime, &bridge),
        [
            "python/dinkster_runtime/new_family.py:5 binds dk_new_family_reserve, which the runtime does not export",
            "python/dinkster_runtime/new_family.py:6 binds dk_new_*_unpark, which the runtime does not export",
        ]
    );
    assert_eq!(
        miscounted(&runtime, &bridge),
        ["python/dinkster_runtime/new_family.py:3 gives dk_new_family_create 2 arguments; crates/new-family/src/lib.rs:4 takes 4"]
    );
    assert_eq!(
        unadmitted(&runtime, &bridge),
        ["python/dinkster_runtime/new_family.py:4 binds dk_new_family_open, which opens weights at crates/new-family/src/lib.rs:13 without an admission"]
    );
    assert_eq!(
        bridge
            .sizes
            .iter()
            .map(|size| size.line)
            .collect::<Vec<_>>(),
        [7, 8, 9]
    );
}
