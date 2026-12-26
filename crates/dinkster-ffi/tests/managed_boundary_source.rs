//! Source rules for managed execution, read from every file the port crates compile.
//!
//! These rules are diagnostics: counts over the whole tree of what does not yet go
//! through the shared runtime, families that are not managed included. They are not what
//! decides whether managed execution holds. A file can hold a managed model beside others
//! that are not, and a signature can carry an admission its body never reads, so neither
//! a list of files nor a parameter type says what runs managed. That is decided by
//! `managed_acceptance.rs`, which asks the registration and calls the exports. The one
//! rule here it depends on is the last: every export that opens weights is called there.
//!
//! A port supplies math, layouts, lifetimes and valid splits. Allocation, placement,
//! eviction and device choice belong to the shared runtime. These rules hold a file to
//! that whether or not anyone listed it: the census follows the `mod` declarations of
//! `dinkster-models` and `dinkster-ffi` from their crate roots, so a file is covered from
//! the commit that compiles it.
//!
//! The names below are the managed surface as the source spells it. They change only when
//! the source renames what they refer to. The rules and their assertions do not.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Traits whose implementors managed execution runs.
const MANAGED_MODEL_TRAITS: &[&str] = &["DiffusionModel"];

/// What an implementor says about its own memory. A managed implementor states each one
/// itself; an inherited default cannot tell "holds nothing" from "forgot to say".
const RESOURCE_DECLARATIONS: &[&str] = &["managed", "managed_mut"];

/// What an export receives when its call was admitted: the number of the call's grant.
const ADMISSION_TYPES: &[&str] = &["grant: u64"];

/// How a body answers to the worker's grants, as the source spells it once white space is
/// removed: it starts a call on its handle. Every method that starts one is named from
/// `run`: a managed handle starts it only under a grant its thread bound, and refuses
/// the kind that carries no grant.
const GRANT_CHECKS: &[&str] = &["execution.run"];

/// How a body asks whether a managed call is open before it starts work on a model that
/// was loaded without a grant: by a check a managed handle shares with it, or by asking
/// the process.
const OPEN_CALL_CHECKS: &[&str] = &[
    "execution.run",
    "ensure_no_managed_call(",
    "managed_call_open(",
    "ungranted_backend(",
];

/// A shared path where weights leave a device and may be copied into host memory that no
/// admission counted: what leaves, the function of a store it leaves through, how that
/// function asks whether a copy would be uncounted, and the steps that take host memory
/// or give something up, none of which may come before it has asked. A park export asks
/// nothing about an open managed call; for a model loaded without a grant each of these
/// does.
struct PathOffADevice {
    leaves: &'static str,
    file: &'static str,
    function: &'static str,
    asks: &'static str,
    then: &'static [&'static str],
}

/// How a store asks whether a copy to the host would be counted by no admission.
const UNCOUNTED_COPY_CHECK: &str = "host_copy_is_uncounted(";

const PATHS_OFF_A_DEVICE: &[PathOffADevice] = &[
    PathOffADevice {
        leaves: "the mirror a store that is not paged makes of its blocks on its first park, \
                 and the stem parked with them",
        file: "crates/dinkster-nn/src/streamer.rs",
        function: "park_to_pinned_host",
        asks: UNCOUNTED_COPY_CHECK,
        then: &[
            "park_to_pinned_host(",
            ".park(",
            "admit_required(",
            "alloc_huge_unpinned(",
            "copy_from_vmm(",
        ],
    },
    PathOffADevice {
        leaves: "the blocks of a weight arena that is parked whole, those a merge changed \
                 among them",
        file: "crates/dinkster-nn/src/weight_arena.rs",
        function: "save_to_host",
        asks: UNCOUNTED_COPY_CHECK,
        then: &[
            "clear_gpu_resident_prefixes(",
            "clamp_gpu_resident_prefixes(",
            "ensure_host_ram_budget(",
            "host_buffer(",
            "copy_to_host(",
        ],
    },
    PathOffADevice {
        leaves: "the blocks a park may only leave to their checkpoint, refused whole when \
                 the checkpoint cannot give one back",
        file: "crates/dinkster-nn/src/weight_arena.rs",
        function: "give_back_to_checkpoint",
        asks: "UncountedHostCopy",
        then: &[
            "release_sources_run_on(",
            "release_unheld_sources(",
            "try_evict_on_park(",
            "clear_gpu_resident_prefixes(",
        ],
    },
    PathOffADevice {
        leaves: "part of a weight arena, given back to another user of the device",
        file: "crates/dinkster-nn/src/weight_arena.rs",
        function: "reclaim",
        asks: UNCOUNTED_COPY_CHECK,
        then: &["shrink_in_place(", "shrink("],
    },
    PathOffADevice {
        leaves: "weights kept resident beside the blocks, such as a stem",
        file: "crates/dinkster-nn/src/resident_weights.rs",
        function: "unload",
        asks: UNCOUNTED_COPY_CHECK,
        then: &["alloc_huge_unpinned(", "copy_to_host(", "unmap_all("],
    },
];

/// Where the stores of weights live: every function there that copies from a device to
/// the host is judged.
const STORES: &str = "crates/dinkster-nn/src";

/// How a function of a store copies from a device into host memory.
const COPIES_OFF_A_DEVICE: &[&str] = &["copy_to_host", "copy_from_vmm("];

/// Functions of the stores that copy from a device to the host, are no path in
/// `PATHS_OFF_A_DEVICE` and need not ask, by why.
const COPIES_THAT_NEED_NOT_ASK: &[(&str, &[&str])] = &[(
    "brings bytes an adapter was merged into back from scratch, in a load or a merge: work \
     the exports of a model loaded without a grant refuse to start beside an open call",
    &["merge_int8_convrot", "merge_bf16", "write_merged_host"],
)];

/// What a park is refused for is what it would have to copy, so the count has to hold
/// everything only the device has: by what is counted, the function that counts it and
/// what that function has to name.
const WHAT_A_PARK_WOULD_COPY: &[(&str, &str, &str, &[&str])] = &[
    (
        "the stem and, for a store that is not paged and has no mirror yet, every block",
        "crates/dinkster-nn/src/streamer.rs",
        "park_copy_bytes",
        &[
            "stem.park_copy_bytes(",
            "parked_mirror",
            "block_caps_bytes(",
        ],
    ),
    (
        "the bytes only the device holds of each block the checkpoint cannot give back",
        "crates/dinkster-nn/src/weight_arena.rs",
        "park_copy_bytes",
        &["can_block_evict_directly_on_park(", "on_device_alone("],
    ),
    (
        "a block a merge changed, which the checkpoint gives back only when the merge can \
         be made again",
        "crates/dinkster-nn/src/shared_host.rs",
        "can_block_evict_directly_on_park",
        &["dirty_host_mutation", "merges_can_be_made_again"],
    ),
];

/// Exports that take a handle a managed load returns and answer to no grant, by what
/// each does. A name is listed for what its body does today: the rule reports a name here
/// that is no such export or that does answer to a grant. Being listed says an export
/// needs no grant as the source stands, not that it takes no memory: a park takes host
/// memory when its store is not paged, and whether a managed load can reach such a store
/// is judged where the exports are called.
const NEEDS_NO_GRANT: &[(&str, &[&str])] = &[
    (
        "frees the handle",
        &[
            "dk_flux_text_encoder_destroy",
            "dk_mgpu_diffusion_engine_destroy",
            "dk_minimax_audio_vae_destroy",
            "dk_minimax_video_vae_destroy",
            "dk_qwen3vl_encoder_destroy",
            "dk_qwen_image_text_encoder_destroy",
            "dk_vae_engine_destroy",
            "dk_wan_text_encoder_destroy",
            "dk_wan_video_vae_destroy",
        ],
    ),
    (
        "gives device memory back; a store that is not paged builds a host mirror for it \
         under a required host admission, which no grant covers",
        &[
            "dk_diffusion_park_rank",
            "dk_flux_text_encoder_park",
            "dk_flux_vae_park",
            "dk_minimax_audio_vae_park_to_host",
            "dk_minimax_video_vae_park_to_host",
            "dk_qwen3vl_park_to_host",
            "dk_qwen_image_text_encoder_park",
            "dk_wan_text_encoder_park",
            "dk_wan_video_vae_park",
        ],
    ),
    (
        "reads a size, a shape or whether the weights are parked",
        &[
            "dk_diffusion_mapped_bytes",
            "dk_flux_text_encoder_mapped_bytes",
            "dk_flux_text_rows",
            "dk_flux_text_width",
            "dk_flux_vae_image_shape",
            "dk_flux_vae_mapped_bytes",
            "dk_minimax_audio_vae_is_parked",
            "dk_minimax_audio_vae_mapped_vmm_bytes",
            "dk_minimax_video_vae_is_parked",
            "dk_minimax_video_vae_mapped_vmm_bytes",
            "dk_minimax_video_vae_output_shape",
            "dk_qwen3vl_encoder_hidden_size",
            "dk_qwen3vl_mapped_vmm_bytes",
            "dk_qwen_image_text_encoder_mapped_bytes",
            "dk_qwen_image_text_rows",
            "dk_vae_z_channels",
            "dk_wan_text_encoder_mapped_bytes",
            "dk_wan_text_rows",
            "dk_wan_text_width",
            "dk_wan_video_vae_decoded_shape",
            "dk_wan_video_vae_latent_channels",
            "dk_wan_video_vae_mapped_bytes",
        ],
    ),
    (
        "names the owners of weights already loaded",
        &[
            "dk_diffusion_factor_owners",
            "dk_diffusion_weight_owners",
            "dk_flux_text_encoder_weight_owners",
            "dk_flux_vae_weight_owners",
            "dk_h3_audio_weight_owners",
            "dk_h3_frame_weight_owners",
            "dk_qwen3vl_vision_owners",
            "dk_qwen3vl_weight_owners",
            "dk_qwen_image_text_encoder_weight_owners",
            "dk_wan_text_encoder_weight_owners",
            "dk_wan_video_vae_weight_owners",
        ],
    ),
];

/// Exports that take an engine only loads without a grant return and do not ask whether
/// a managed call is open, by what each does. As with `NEEDS_NO_GRANT`, a name is listed
/// for what its body does today, and being listed says the export starts no work on the
/// model as the source stands, not that it takes no memory. A park is listed for what
/// the stores of its weights do beside an open call (`PATHS_OFF_A_DEVICE`), not for
/// anything its own body asks.
const NEEDS_NO_OPEN_CALL_CHECK: &[(&str, &[&str])] = &[
    (
        "frees the engine",
        &[
            "dk_block_graph_destroy",
            "dk_clip_text_engine_destroy",
            "dk_flux_engine_destroy",
            "dk_h3_engine_destroy",
            "dk_llm_engine_destroy",
            "dk_ltx2_engine_destroy",
            "dk_mgpu_flux_engine_destroy",
            "dk_mgpu_llm_engine_destroy",
            "dk_mgpu_wan_engine_destroy",
            "dk_nextdit_engine_destroy",
            "dk_qwen_image_engine_destroy",
            "dk_t5_encoder_destroy",
            "dk_unet_engine_destroy",
            "dk_wan_engine_destroy",
            "dk_wan_vae_engine_destroy",
        ],
    ),
    (
        "gives device memory back; beside an open call the stores of its weights leave \
         blocks to their checkpoint or refuse the copy to the host themselves",
        &[
            "dk_block_graph_park",
            "dk_clip_text_park_to_host",
            "dk_flux_park_to_host",
            "dk_h3_park_to_host",
            "dk_ltx2_park_to_host",
            "dk_nextdit_park_to_host",
            "dk_qwen_image_park_to_host",
            "dk_t5_encoder_park_to_host",
            "dk_unet_park_to_host",
            "dk_wan_park_to_host",
            "dk_wan_vae_park_to_host",
        ],
    ),
    (
        "reads a size, a shape or a state",
        &[
            "dk_block_graph_num_resident",
            "dk_clip_text_has_projection",
            "dk_clip_text_hidden_size",
            "dk_flux_engine_num_resident",
            "dk_flux_is_parked",
            "dk_flux_mapped_vmm_bytes",
            "dk_flux_read_pv_skip_stats",
            "dk_h3_engine_num_resident",
            "dk_h3_is_parked",
            "dk_h3_mapped_vmm_bytes",
            "dk_llm_engine_resident_ram_bytes",
            "dk_ltx2_engine_num_resident",
            "dk_ltx2_is_parked",
            "dk_ltx2_mapped_vmm_bytes",
            "dk_t5_encoder_hidden_size",
            "dk_t5_encoder_is_umt5",
            "dk_unet_is_parked",
            "dk_unet_mapped_vmm_bytes",
            "dk_wan_engine_num_resident",
            "dk_wan_is_parked",
            "dk_wan_mapped_vmm_bytes",
            "dk_wan_read_pv_skip_stats",
            "dk_wan_vae_patch_size",
            "dk_wan_vae_z_dim",
        ],
    ),
    (
        "sets or clears how later passes run, and reads no file",
        &[
            "dk_flux_clear_adapter_hooks",
            "dk_flux_clear_window_plan",
            "dk_flux_reset_hook_schedules",
            "dk_flux_set_explicit_hook_strengths",
            "dk_flux_set_pv_skip_eps",
            "dk_flux_set_window_plan",
            "dk_flux_update_hook_step_scales",
            "dk_h3_clear_adapter_hooks",
            "dk_h3_reset_hook_schedules",
            "dk_h3_set_explicit_hook_strengths",
            "dk_h3_update_hook_step_scales",
            "dk_mgpu_flux_set_window_plan",
            "dk_mgpu_wan_set_window_plan",
            "dk_unet_clear_adapter_hooks",
            "dk_unet_clear_window_plan",
            "dk_unet_detach_animatediff",
            "dk_unet_reset_hook_schedules",
            "dk_unet_reset_step_state",
            "dk_unet_set_explicit_hook_strengths",
            "dk_unet_set_window_plan",
            "dk_unet_update_hook_step_scales",
            "dk_wan_clear_adapter_hooks",
            "dk_wan_clear_window_plan",
            "dk_wan_reset_hook_schedules",
            "dk_wan_set_explicit_hook_strengths",
            "dk_wan_set_pv_skip_eps",
            "dk_wan_set_window_plan",
            "dk_wan_update_hook_step_scales",
        ],
    ),
];

/// Crates whose files are port code: the models and the exports that load them.
const PORT_CRATES: &[&str] = &["crates/dinkster-models", "crates/dinkster-ffi"];

/// The crate that owns device and host memory.
const MEMORY_CRATE: &str = "crates/dinkster-hal";

/// Ports that run managed today. They must be found, and found conforming to the rule
/// about declarations, or the census is not reading what it claims to.
const MANAGED_PORTS: &[&str] = &[
    "UnifiedMiniMaxH3Model",
    "UnifiedFluxModel",
    "UnifiedQwenImageModel",
    "UnifiedWanModel",
];

/// Module files, relative to the workspace, that are no part of managed execution.
///
/// A file named here is exempt from the port rules and in exchange may not be named by
/// any file that is not: unported code stays where managed loading cannot reach it. The
/// files of `MANAGED_PORTS` can never be named here.
const UNMANAGED_MODULES: &[&str] = &[];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Finding {
    file: String,
    line: usize,
    what: String,
}

fn report(findings: &[Finding]) -> String {
    let mut out = format!("{} finding(s)\n", findings.len());
    for f in findings {
        out.push_str(&format!("  {}:{}: {}\n", f.file, f.line, f.what));
    }
    out
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `source` with comments and the insides of string and character literals replaced by
/// spaces. Line breaks stay, so an offset still names its line.
fn without_comments_and_literals(source: &str) -> Vec<u8> {
    let src = source.as_bytes();
    let mut out = src.to_vec();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for b in &mut out[from..to.min(src.len())] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    };
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        if rest.starts_with(b"//") {
            let end = rest
                .iter()
                .position(|&b| b == b'\n')
                .map_or(src.len(), |n| i + n);
            blank(&mut out, i, end);
            i = end;
        } else if rest.starts_with(b"/*") {
            let (mut depth, mut j) = (1, i + 2);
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
            blank(&mut out, i, j);
            i = j;
        } else if let Some((open, hashes)) = raw_string_start(src, i) {
            let mut close = vec![b'"'];
            close.resize(1 + hashes, b'#');
            let body = open + 1;
            let end = (body..src.len())
                .find(|&j| src[j..].starts_with(&close))
                .unwrap_or(src.len());
            blank(&mut out, body, end);
            i = (end + close.len()).min(src.len());
        } else if src[i] == b'"' {
            let mut j = i + 1;
            while j < src.len() && src[j] != b'"' {
                j += if src[j] == b'\\' { 2 } else { 1 };
            }
            blank(&mut out, i + 1, j);
            i = j + 1;
        } else if src[i] == b'\'' {
            // A character literal closes within a few bytes; a lifetime never closes.
            let end = if src.get(i + 1) == Some(&b'\\') {
                (i + 3..src.len().min(i + 12)).find(|&j| src[j] == b'\'')
            } else {
                let width = source[i + 1..].chars().next().map_or(1, char::len_utf8);
                (src.get(i + 1 + width) == Some(&b'\'')).then_some(i + 1 + width)
            };
            match end {
                Some(end) => {
                    blank(&mut out, i + 1, end);
                    i = end + 1;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    out
}

/// The opening quote of a raw string that starts at `i`, and its number of hashes.
fn raw_string_start(src: &[u8], i: usize) -> Option<(usize, usize)> {
    if i > 0 && is_ident(src[i - 1]) {
        return None;
    }
    let mut j = i;
    if src.get(j) == Some(&b'b') {
        j += 1;
    }
    if src.get(j) != Some(&b'r') {
        return None;
    }
    j += 1;
    let hashes = src[j..].iter().take_while(|&&b| b == b'#').count();
    (src.get(j + hashes) == Some(&b'"')).then_some((j + hashes, hashes))
}

/// The offset just past the bracket that closes the one at `open`.
fn matching(text: &[u8], open: usize) -> usize {
    let (left, right) = match text[open] {
        b'{' => (b'{', b'}'),
        b'(' => (b'(', b')'),
        b'[' => (b'[', b']'),
        other => panic!("not a bracket: {}", other as char),
    };
    let mut depth = 0usize;
    for (j, &b) in text.iter().enumerate().skip(open) {
        if b == left {
            depth += 1;
        } else if b == right {
            depth -= 1;
            if depth == 0 {
                return j + 1;
            }
        }
    }
    text.len()
}

/// The end of the item that starts at `from`: past its closing brace, or past the
/// semicolon when it has no body.
fn item_end(text: &[u8], from: usize) -> usize {
    let mut j = from;
    while j < text.len() {
        match text[j] {
            b'(' | b'[' => j = matching(text, j),
            b'{' => return matching(text, j),
            b';' => return j + 1,
            _ => j += 1,
        }
    }
    text.len()
}

fn is_test_attribute(attribute: &str) -> bool {
    let compact: String = attribute.chars().filter(|c| !c.is_whitespace()).collect();
    if compact == "test" || compact.ends_with("::test") {
        return true;
    }
    compact.starts_with("cfg(")
        && !compact.contains("not(test")
        && compact
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|word| word == "test")
}

/// What the compiler builds outside tests: `source` without comments, literal contents,
/// or any item under `#[test]` or `#[cfg(test)]`.
fn production_text(source: &str) -> String {
    let mut text = without_comments_and_literals(source);
    let mut i = 0;
    while i + 1 < text.len() {
        if text[i] == b'#' && text[i + 1] == b'[' {
            let close = matching(&text, i + 1);
            let attribute = String::from_utf8_lossy(&text[i + 2..close - 1]).into_owned();
            if is_test_attribute(&attribute) {
                // Further attributes belong to the same item.
                let mut body = close;
                loop {
                    while body < text.len() && text[body].is_ascii_whitespace() {
                        body += 1;
                    }
                    if text[body..].starts_with(b"#[") {
                        body = matching(&text, body + 1);
                    } else {
                        break;
                    }
                }
                let end = item_end(&text, body);
                for b in &mut text[i..end] {
                    if *b != b'\n' {
                        *b = b' ';
                    }
                }
                i = end;
                continue;
            }
            i = close;
        } else {
            i += 1;
        }
    }
    String::from_utf8(text).expect("blanking keeps the source valid UTF-8")
}

fn line_of(text: &str, offset: usize) -> usize {
    text.as_bytes()[..offset]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

/// Offsets where `word` stands as a whole identifier.
fn occurrences<'a>(text: &'a str, word: &'a str) -> impl Iterator<Item = usize> + 'a {
    let bytes = text.as_bytes();
    text.match_indices(word)
        .map(|(at, _)| at)
        .filter(move |&at| {
            (at == 0 || !is_ident(bytes[at - 1]))
                && bytes.get(at + word.len()).is_none_or(|&b| !is_ident(b))
        })
}

fn skip_space(text: &[u8], mut at: usize) -> usize {
    while at < text.len() && text[at].is_ascii_whitespace() {
        at += 1;
    }
    at
}

fn ident_at(text: &str, at: usize) -> &str {
    let bytes = text.as_bytes();
    let end = (at..bytes.len())
        .find(|&j| !is_ident(bytes[j]))
        .unwrap_or(bytes.len());
    &text[at..end]
}

/// `text` with every export a `macro_rules!` of the file defines written out where the
/// macro is invoked, under the names and types the invocation gives it.
///
/// An export whose name is a macro's argument is spelled nowhere as `fn dk_...`, so a
/// rule that reads signatures would not see it. An invocation is replaced by the macro's
/// body on one line, followed by as many line breaks as it had, so every line of the file
/// keeps its number. Only macros with one arm whose body defines an `extern` function are
/// expanded, and only their `$name` arguments.
fn with_export_macros_written_out(text: &str) -> String {
    let bytes = text.as_bytes();
    // Each macro: its name, the names of its arguments in order, and its body.
    let mut macros: Vec<(&str, Vec<&str>, &str)> = Vec::new();
    let mut definitions: Vec<(usize, usize)> = Vec::new();
    for at in occurrences(text, "macro_rules") {
        let bang = skip_space(bytes, at + "macro_rules".len());
        if bytes.get(bang) != Some(&b'!') {
            continue;
        }
        let name_at = skip_space(bytes, bang + 1);
        let name = ident_at(text, name_at);
        let open = skip_space(bytes, name_at + name.len());
        if name.is_empty() || bytes.get(open) != Some(&b'{') {
            continue;
        }
        let end = matching(bytes, open);
        definitions.push((at, end));
        let pattern = skip_space(bytes, open + 1);
        if bytes.get(pattern) != Some(&b'(') {
            continue;
        }
        let pattern_end = matching(bytes, pattern);
        let arrow = skip_space(bytes, pattern_end);
        if !text[arrow..].starts_with("=>") {
            continue;
        }
        let body = skip_space(bytes, arrow + 2);
        if bytes.get(body) != Some(&b'{') {
            continue;
        }
        let body_end = matching(bytes, body);
        // A second arm would need the invocation matched against each pattern.
        let rest = text[body_end..end - 1]
            .trim()
            .trim_start_matches(';')
            .trim();
        let body = &text[body + 1..body_end - 1];
        if !rest.is_empty() || !body.contains("extern") {
            continue;
        }
        let arguments = text[pattern + 1..pattern_end - 1]
            .split(',')
            .filter_map(|argument| argument.trim().strip_prefix('$'))
            .map(|argument| argument.split(':').next().unwrap().trim())
            .collect();
        macros.push((name, arguments, body));
    }
    let mut written = String::with_capacity(text.len());
    let mut from = 0;
    let mut invocations: Vec<(usize, usize, String)> = Vec::new();
    for (name, arguments, body) in &macros {
        for at in occurrences(text, name) {
            let bang = at + name.len();
            let open = skip_space(bytes, bang + 1);
            if bytes.get(bang) != Some(&b'!')
                || !matches!(bytes.get(open), Some(b'(' | b'{' | b'['))
                || definitions
                    .iter()
                    .any(|&(start, end)| start <= at && at < end)
            {
                continue;
            }
            let end = matching(bytes, open);
            let given: Vec<&str> = text[open + 1..end - 1].split(',').map(str::trim).collect();
            let mut expanded = String::new();
            let mut rest = *body;
            while let Some(dollar) = rest.find('$') {
                expanded.push_str(&rest[..dollar]);
                let argument = ident_at(rest, dollar + 1);
                match arguments.iter().position(|known| *known == argument) {
                    Some(place) if place < given.len() => expanded.push_str(given[place]),
                    _ => expanded.push_str(&rest[dollar..dollar + 1 + argument.len()]),
                }
                rest = &rest[dollar + 1 + argument.len()..];
            }
            expanded.push_str(rest);
            let lines = text[at..end].matches('\n').count();
            let expanded = expanded.replace('\n', " ") + &"\n".repeat(lines);
            invocations.push((at, end, expanded));
        }
    }
    invocations.sort();
    for (at, end, expanded) in invocations {
        if at < from {
            continue;
        }
        written.push_str(&text[from..at]);
        written.push_str(&expanded);
        from = end;
    }
    written.push_str(&text[from..]);
    written
}

/// One production source file of a crate, with the text the rules read.
struct SourceFile {
    /// Path relative to the workspace, with forward slashes.
    path: String,
    text: String,
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Every file `krate` compiles outside tests, found by following `mod` declarations from
/// its root. A module declared only under `#[cfg(test)]` is not followed.
fn production_files(root: &Path, krate: &str) -> Vec<SourceFile> {
    let src = root.join(krate).join("src");
    let mut queue: Vec<PathBuf> = ["lib.rs", "main.rs"]
        .iter()
        .map(|name| src.join(name))
        .filter(|p| p.is_file())
        .collect();
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    while let Some(path) = queue.pop() {
        if !seen.insert(path.clone()) {
            continue;
        }
        let source =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let text = with_export_macros_written_out(&production_text(&source));
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let own_dir = path.parent().unwrap().to_path_buf();
        let children = if matches!(stem.as_str(), "lib" | "main" | "mod") {
            own_dir
        } else {
            own_dir.join(&stem)
        };
        for at in occurrences(&text, "mod") {
            let name_at = skip_space(text.as_bytes(), at + 3);
            let name = ident_at(&text, name_at);
            let after = skip_space(text.as_bytes(), name_at + name.len());
            if name.is_empty() || text.as_bytes().get(after) != Some(&b';') {
                continue;
            }
            let flat = children.join(format!("{name}.rs"));
            let nested = children.join(name).join("mod.rs");
            if flat.is_file() {
                queue.push(flat);
            } else if nested.is_file() {
                queue.push(nested);
            }
        }
        files.push(SourceFile {
            path: relative(root, &path),
            text,
        });
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    files
}

struct ImplBlock {
    /// The trait's last path segment, or `None` for an inherent block.
    trait_name: Option<String>,
    type_name: String,
    at: usize,
    /// Functions defined directly in the block: name, offset, and text from the name to
    /// the body.
    functions: Vec<(String, usize, String)>,
}

fn last_segment(path: &str) -> String {
    let path = path.split('<').next().unwrap_or(path);
    path.rsplit("::").next().unwrap_or(path).trim().to_string()
}

fn impl_blocks(text: &str) -> Vec<ImplBlock> {
    let bytes = text.as_bytes();
    let mut blocks = Vec::new();
    for at in occurrences(text, "impl") {
        let Some(open) = (at..bytes.len()).find(|&j| bytes[j] == b'{' || bytes[j] == b';') else {
            continue;
        };
        if bytes[open] != b'{' {
            continue;
        }
        let mut header = text[at + 4..open].trim();
        if header.starts_with('<') {
            // Generic parameters of the block itself.
            let mut depth = 0;
            let close = header
                .char_indices()
                .find(|&(_, c)| {
                    depth += match c {
                        '<' => 1,
                        '>' => -1,
                        _ => 0,
                    };
                    depth == 0
                })
                .map_or(0, |(j, _)| j + 1);
            header = header[close..].trim();
        }
        let header = header.split(" where ").next().unwrap_or(header);
        let (trait_name, type_name) = match header.split_once(" for ") {
            Some((trait_path, ty)) => (Some(last_segment(trait_path)), last_segment(ty)),
            None => (None, last_segment(header)),
        };
        let end = matching(bytes, open);
        let mut functions = Vec::new();
        let mut j = open + 1;
        while j < end - 1 {
            match bytes[j] {
                b'{' | b'(' | b'[' => j = matching(bytes, j),
                b'f' if text[j..].starts_with("fn")
                    && !is_ident(bytes[j - 1])
                    && bytes.get(j + 2).is_some_and(|b| b.is_ascii_whitespace()) =>
                {
                    let name_at = skip_space(bytes, j + 2);
                    let name = ident_at(text, name_at).to_string();
                    let body = item_end(bytes, name_at);
                    let open_body = (name_at..body).find(|&k| bytes[k] == b'{').unwrap_or(body);
                    functions.push((name, name_at, text[name_at..open_body].to_string()));
                    j = body;
                }
                _ => j += 1,
            }
        }
        blocks.push(ImplBlock {
            trait_name,
            type_name,
            at,
            functions,
        });
    }
    blocks
}

/// An exported C function: its name, where it is, and its parameters as written.
struct Export {
    name: String,
    at: usize,
    parameters: Vec<String>,
    returns: String,
}

fn exports(text: &str) -> Vec<Export> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    for at in occurrences(text, "extern") {
        // The ABI string was blanked to its quotes.
        let mut j = skip_space(bytes, at + 6);
        if bytes.get(j) != Some(&b'"') {
            continue;
        }
        j = (j + 1..bytes.len())
            .find(|&k| bytes[k] == b'"')
            .map_or(bytes.len(), |k| k + 1);
        j = skip_space(bytes, j);
        if !text[j..].starts_with("fn") {
            continue;
        }
        let name_at = skip_space(bytes, j + 2);
        let name = ident_at(text, name_at);
        let open = skip_space(bytes, name_at + name.len());
        if name.is_empty() || bytes.get(open) != Some(&b'(') {
            continue;
        }
        let close = matching(bytes, open);
        let mut parameters = Vec::new();
        let (mut depth, mut start) = (0i32, open + 1);
        for k in open + 1..close {
            match bytes[k] {
                b'(' | b'[' | b'<' => depth += 1,
                b'>' if bytes[k - 1] == b'-' => {}
                b']' | b'>' => depth -= 1,
                b')' if k + 1 < close => depth -= 1,
                b',' | b')' if depth == 0 => {
                    let parameter = text[start..k]
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !parameter.is_empty() {
                        parameters.push(parameter);
                    }
                    start = k + 1;
                }
                _ => {}
            }
        }
        let body = (close..bytes.len())
            .find(|&k| bytes[k] == b'{' || bytes[k] == b';')
            .unwrap_or(close);
        let returns = text[close..body]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        found.push(Export {
            name: name.to_string(),
            at: name_at,
            parameters,
            returns,
        });
    }
    found
}

/// The body of the function whose name starts at `from`: the offsets of its braces, or
/// `None` for a declaration without one.
fn body_of(text: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut j = from;
    while j < text.len() {
        match text[j] {
            b'(' | b'[' => j = matching(text, j),
            b'{' => return Some((j, matching(text, j))),
            b';' => return None,
            _ => j += 1,
        }
    }
    None
}

/// Every function a file defines, exports and methods included: its name and its body.
fn functions(text: &str) -> Vec<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    for at in occurrences(text, "fn") {
        let name_at = skip_space(bytes, at + 2);
        let name = ident_at(text, name_at);
        // A function pointer type has no name.
        if name.is_empty() {
            continue;
        }
        if let Some((open, close)) = body_of(bytes, name_at + name.len()) {
            found.push((name, &text[open..close]));
        }
    }
    found
}

/// The names a body calls as plain functions. A method call is not one: `engine.sample()`
/// says nothing about a function `sample` of the crate.
fn called(body: &str) -> BTreeSet<&str> {
    let bytes = body.as_bytes();
    let mut names = BTreeSet::new();
    let mut j = 0;
    while j < bytes.len() {
        if !is_ident(bytes[j]) {
            j += 1;
            continue;
        }
        let name = ident_at(body, j);
        let after = skip_space(bytes, j + name.len());
        if bytes.get(after) == Some(&b'(') && (j == 0 || bytes[j - 1] != b'.') {
            names.insert(name);
        }
        j += name.len();
    }
    names
}

/// The names among `functions` whose bodies answer to a grant: by a check of their own,
/// or by calling a function that does. A name several functions share answers only when
/// every one of them does, since a call by name does not say which is meant.
fn answering<'a>(functions: &[(&'a str, &'a str)], checks: &[&str]) -> BTreeSet<&'a str> {
    let direct = |body: &str| {
        let compact: String = body.chars().filter(|c| !c.is_whitespace()).collect();
        checks.iter().any(|check| compact.contains(check))
    };
    let bodies: Vec<(&str, bool, BTreeSet<&str>)> = functions
        .iter()
        .map(|&(name, body)| (name, direct(body), called(body)))
        .collect();
    let mut answering = BTreeSet::new();
    loop {
        let next: BTreeSet<&str> = bodies
            .iter()
            .map(|(name, ..)| *name)
            .filter(|name| {
                bodies
                    .iter()
                    .filter(|(other, ..)| other == name)
                    .all(|(_, direct, calls)| *direct || !calls.is_disjoint(&answering))
            })
            .collect();
        if next == answering {
            return answering;
        }
        answering = next;
    }
}

/// What the memory crate offers that hands out memory or reports how much is left.
struct MemoryApi {
    /// `Type::function` pairs that return freshly allocated or reserved memory.
    raw_allocators: BTreeSet<(String, String)>,
    /// Methods of the backend and its pool that report device budget or free memory.
    budget_readers: BTreeSet<String>,
}

/// The types that know how much memory a device or the host has left.
const MEMORY_OWNERS: &[&str] = &["CudaBackend", "PhysicalVmmPool", "HostRamPool"];

const BUDGET_WORDS: &[&str] = &[
    "budget",
    "free",
    "reachable",
    "headroom",
    "deficit",
    "allocated",
    "reclaimable",
    "waiting",
];

/// The crate whose files are models. The exports beside them apply grants and report
/// telemetry, which reads the same figures without deciding anything for a model.
const MODEL_CRATE: &str = "crates/dinkster-models";

/// Words that mark a statement as memory policy: how much to leave free, hold back or
/// give up.
const POLICY_WORDS: &[&str] = &["headroom", "reserve", "budget", "park", "margin"];

fn memory_api(root: &Path) -> MemoryApi {
    let mut api = MemoryApi {
        raw_allocators: BTreeSet::new(),
        budget_readers: BTreeSet::new(),
    };
    for file in production_files(root, MEMORY_CRATE) {
        for block in impl_blocks(&file.text) {
            for (name, _, signature) in &block.functions {
                let returns = signature.rsplit_once("->").map_or("", |(_, r)| r);
                let hands_out = block.trait_name.is_none()
                    && ["alloc", "reserve", "map_"]
                        .iter()
                        .any(|p| name.starts_with(p))
                    && (returns.contains("Self") || returns.contains("*mut"));
                if hands_out {
                    api.raw_allocators
                        .insert((block.type_name.clone(), name.clone()));
                }
                // `ensure_host_ram_budget` asks the pool for room; it reports nothing to
                // do arithmetic with.
                let reports = MEMORY_OWNERS.contains(&block.type_name.as_str())
                    && returns.trim() == "usize"
                    && !name.starts_with("ensure_")
                    && BUDGET_WORDS.iter().any(|word| name.contains(word));
                if reports {
                    api.budget_readers.insert(name.clone());
                }
            }
        }
    }
    api
}

struct Census {
    files: Vec<SourceFile>,
    api: MemoryApi,
    unmanaged: BTreeSet<String>,
}

impl Census {
    fn of(root: &Path, unmanaged: &[&str]) -> Self {
        let files = PORT_CRATES
            .iter()
            .flat_map(|krate| production_files(root, krate))
            .collect();
        Self {
            files,
            api: memory_api(root),
            unmanaged: unmanaged.iter().map(|path| path.to_string()).collect(),
        }
    }

    fn managed_files(&self) -> impl Iterator<Item = &SourceFile> {
        self.files
            .iter()
            .filter(|file| !self.unmanaged.contains(&file.path))
    }

    /// Implementations of a managed trait in managed files: type, file and line, and the
    /// declarations each leaves to the trait's default.
    fn managed_models(&self) -> Vec<(String, String, usize, Vec<&'static str>)> {
        let mut models = Vec::new();
        for file in self.managed_files() {
            for block in impl_blocks(&file.text) {
                let managed = block
                    .trait_name
                    .as_deref()
                    .is_some_and(|name| MANAGED_MODEL_TRAITS.contains(&name));
                if !managed {
                    continue;
                }
                let inherited = RESOURCE_DECLARATIONS
                    .iter()
                    .copied()
                    .filter(|wanted| !block.functions.iter().any(|(name, ..)| name == wanted))
                    .collect();
                models.push((
                    block.type_name,
                    file.path.clone(),
                    line_of(&file.text, block.at),
                    inherited,
                ));
            }
        }
        models
    }

    fn undeclared_resources(&self) -> Vec<Finding> {
        self.managed_models()
            .into_iter()
            .filter(|(.., inherited)| !inherited.is_empty())
            .map(|(model, file, line, inherited)| Finding {
                file,
                line,
                what: format!(
                    "{model} inherits {} instead of stating it",
                    inherited.join(" and ")
                ),
            })
            .collect()
    }

    fn raw_allocations(&self) -> Vec<Finding> {
        let mut findings = Vec::new();
        for file in self.managed_files() {
            let bytes = file.text.as_bytes();
            for (ty, function) in &self.api.raw_allocators {
                for at in occurrences(&file.text, ty) {
                    let mut j = skip_space(bytes, at + ty.len());
                    if file.text[j..].starts_with("as ") || file.text[j..].starts_with("as\n") {
                        findings.push(Finding {
                            file: file.path.clone(),
                            line: line_of(&file.text, at),
                            what: format!(
                                "renames {ty}, which hides its allocations from this census"
                            ),
                        });
                        continue;
                    }
                    if !file.text[j..].starts_with("::") {
                        continue;
                    }
                    j = skip_space(bytes, j + 2);
                    let called = ident_at(&file.text, j);
                    let open = skip_space(bytes, j + called.len());
                    if called == function && bytes.get(open) == Some(&b'(') {
                        findings.push(Finding {
                            file: file.path.clone(),
                            line: line_of(&file.text, at),
                            what: format!("calls {ty}::{function} itself"),
                        });
                    }
                }
            }
        }
        findings.sort();
        findings.dedup();
        findings
    }

    fn budget_arithmetic(&self) -> Vec<Finding> {
        let mut findings = Vec::new();
        for file in self
            .managed_files()
            .filter(|file| file.path.starts_with(MODEL_CRATE))
        {
            let bytes = file.text.as_bytes();
            for reader in &self.api.budget_readers {
                for at in occurrences(&file.text, reader) {
                    let called = bytes.get(skip_space(bytes, at + reader.len())) == Some(&b'(');
                    let on_value = at > 0
                        && bytes[..at].iter().rev().find(|b| !b.is_ascii_whitespace())
                            == Some(&b'.');
                    if called && on_value {
                        findings.push(Finding {
                            file: file.path.clone(),
                            line: line_of(&file.text, at),
                            what: format!("reads device memory with {reader}()"),
                        });
                    }
                }
            }
            // A literal count of mebibytes or gibibytes in a statement about memory
            // policy: `let headroom = (1280 << 20).min(..)`, `avail < (2560 << 20)`.
            for (at, _) in file.text.match_indices("<<") {
                let ends = |b: &u8| matches!(b, b';' | b'{' | b'}');
                let from = bytes[..at].iter().rposition(ends).map_or(0, |j| j + 1);
                let to = bytes[at..]
                    .iter()
                    .position(ends)
                    .map_or(bytes.len(), |j| at + j);
                let statement = file.text[from..to].to_ascii_lowercase();
                if !POLICY_WORDS.iter().any(|word| statement.contains(word)) {
                    continue;
                }
                let amount = file.text[at + 2..].trim_start();
                let unit = ident_at(amount, 0);
                let before = file.text[..at].trim_end();
                let digits = before.len()
                    - before
                        .bytes()
                        .rev()
                        .take_while(|b| b.is_ascii_digit() || *b == b'_')
                        .count();
                let count = &before[digits..];
                let literal =
                    !count.is_empty() && (digits == 0 || !is_ident(before.as_bytes()[digits - 1]));
                if literal && matches!(unit, "20" | "30") {
                    findings.push(Finding {
                        file: file.path.clone(),
                        line: line_of(&file.text, at),
                        what: format!("fixes {count} << {unit} bytes of memory policy"),
                    });
                }
            }
        }
        findings.sort();
        findings
    }

    /// Exports that can load a weight file: they take its path, and either return a handle
    /// or are given one to load on.
    fn weight_loading_exports(&self) -> Vec<(String, String, usize, bool)> {
        const PATH_NAMES: &[&str] = &[
            "ckpt",
            "checkpoint",
            "path",
            "file",
            "weights",
            "adapter",
            "lora",
            "model",
            // Adapter hooks name the adapter files an engine reads when they are attached.
            "hooks",
        ];
        let mut loaders = Vec::new();
        for file in self.managed_files() {
            for export in exports(&file.text) {
                if !export.name.starts_with("dk_") {
                    continue;
                }
                let takes_path = export.parameters.iter().any(|parameter| {
                    let (name, ty) = parameter.split_once(':').unwrap_or((parameter, ""));
                    ty.contains("c_char") && PATH_NAMES.iter().any(|word| name.contains(word))
                });
                // A probe that only reads a header names no device and returns no handle.
                let can_load = export.returns.contains("*mut")
                    || export
                        .parameters
                        .iter()
                        .any(|parameter| parameter.contains("Handle"));
                if !takes_path || !can_load {
                    continue;
                }
                let admitted = export
                    .parameters
                    .iter()
                    .any(|parameter| ADMISSION_TYPES.iter().any(|ty| parameter.contains(ty)));
                loaders.push((
                    export.name,
                    file.path.clone(),
                    line_of(&file.text, export.at),
                    admitted,
                ));
            }
        }
        loaders
    }

    fn unadmitted_loads(&self) -> Vec<Finding> {
        self.weight_loading_exports()
            .into_iter()
            .filter(|(.., admitted)| !admitted)
            .map(|(name, file, line, _)| Finding {
                file,
                line,
                what: format!("{name} opens weights without the call's admission"),
            })
            .collect()
    }

    /// The handle types returned by the loads that carry a grant (`admitted`), or by the
    /// loads that carry none.
    fn handles_returned(&self, admitted: bool) -> BTreeSet<String> {
        let loads: BTreeSet<String> = self
            .weight_loading_exports()
            .into_iter()
            .filter(|(.., carries)| *carries == admitted)
            .map(|(name, ..)| name)
            .collect();
        let mut handles = BTreeSet::new();
        for file in self.managed_files() {
            for export in exports(&file.text) {
                if !loads.contains(&export.name) {
                    continue;
                }
                let returned = export.returns.as_str();
                handles.extend(
                    occurrences(returned, "mut")
                        .map(|at| skip_space(returned.as_bytes(), at + 3))
                        .map(|at| ident_at(returned, at).to_string())
                        .filter(|name| !name.is_empty()),
                );
            }
        }
        handles
    }

    /// The handle types managed loads return: what a call under a grant leaves loaded for
    /// later calls to run on.
    fn managed_handles(&self) -> BTreeSet<String> {
        self.handles_returned(true)
    }

    /// The handle types that only loads without a grant return: engines of families and
    /// of older entries that no managed call loads.
    fn ungranted_handles(&self) -> BTreeSet<String> {
        &self.handles_returned(false) - &self.managed_handles()
    }

    /// Exports that take one of `handles`: name, file, line, the handle, and whether the
    /// export answers to a grant. It does when it takes the number of one, or when its
    /// body or a function of its crate that the body calls holds a check.
    fn exports_on(&self, handles: &BTreeSet<String>) -> Vec<(String, String, usize, String, bool)> {
        self.exports_checking(handles, GRANT_CHECKS)
    }

    /// `exports_on`, with `checks` as the spellings that count as a check.
    fn exports_checking(
        &self,
        handles: &BTreeSet<String>,
        checks: &[&str],
    ) -> Vec<(String, String, usize, String, bool)> {
        let mut found = Vec::new();
        for krate in PORT_CRATES {
            let files: Vec<&SourceFile> = self
                .managed_files()
                .filter(|file| file.path.starts_with(&format!("{krate}/")))
                .collect();
            let functions: Vec<(&str, &str)> = files
                .iter()
                .flat_map(|file| functions(&file.text))
                .collect();
            let answering = answering(&functions, checks);
            for file in &files {
                for export in exports(&file.text) {
                    let taken = handles.iter().find(|handle| {
                        export
                            .parameters
                            .iter()
                            .any(|parameter| occurrences(parameter, handle).next().is_some())
                    });
                    let Some(handle) = taken else { continue };
                    if !export.name.starts_with("dk_") {
                        continue;
                    }
                    let numbered = export
                        .parameters
                        .iter()
                        .any(|parameter| ADMISSION_TYPES.iter().any(|ty| parameter.contains(ty)));
                    found.push((
                        export.name.clone(),
                        file.path.clone(),
                        line_of(&file.text, export.at),
                        handle.clone(),
                        numbered || answering.contains(export.name.as_str()),
                    ));
                }
            }
        }
        found.sort();
        found
    }

    /// Exports on one of `handles` that answer to no grant and are not listed in
    /// `no_grant`, and the names in `no_grant` that are no such export.
    fn ungoverned_exports(
        &self,
        handles: &BTreeSet<String>,
        no_grant: &[(&str, &[&str])],
    ) -> Vec<Finding> {
        Self::unlisted(
            &self.exports_on(handles),
            no_grant,
            [
                "answers to no grant and is not listed as needing none",
                "is listed as needing no grant and answers to one",
                "is listed as needing no grant and is no export on a managed handle",
            ],
        )
    }

    /// Exports on an engine only loads without a grant return that do not ask whether a
    /// managed call is open and are not listed in `no_check`, and the names in `no_check`
    /// that are no such export.
    fn exports_that_do_not_ask(&self, no_check: &[(&str, &[&str])]) -> Vec<Finding> {
        Self::unlisted(
            &self.exports_checking(&self.ungranted_handles(), OPEN_CALL_CHECKS),
            no_check,
            [
                "does not ask whether a managed call is open and is not listed as needing \
                 no check",
                "is listed as needing no check and asks whether a managed call is open",
                "is listed as needing no check and is no export on an engine loaded without \
                 a grant",
            ],
        )
    }

    /// `exports` judged against `listed`. `says` words the three findings: an export
    /// that holds no check and is not listed, one that is listed and holds a check, and a
    /// listed name that is no such export.
    fn unlisted(
        exports: &[(String, String, usize, String, bool)],
        listed: &[(&str, &[&str])],
        says: [&str; 3],
    ) -> Vec<Finding> {
        let named: BTreeSet<&str> = listed
            .iter()
            .flat_map(|(_, names)| names.iter().copied())
            .collect();
        let mut findings = Vec::new();
        for (name, file, line, handle, answers) in exports {
            let what = match (answers, named.contains(name.as_str())) {
                (true, false) | (false, true) => continue,
                (false, false) => format!("{name} takes a {handle}, {}", says[0]),
                (true, true) => format!("{name} {}", says[1]),
            };
            findings.push(Finding {
                file: file.clone(),
                line: *line,
                what,
            });
        }
        for name in named {
            if !exports.iter().any(|(export, ..)| export == name) {
                findings.push(Finding {
                    file: String::new(),
                    line: 0,
                    what: format!("{name} {}", says[2]),
                });
            }
        }
        findings.sort();
        findings
    }

    /// Managed files that name an unmanaged module, and managed ports named as unmanaged.
    fn reached_unmanaged_code(&self) -> Vec<Finding> {
        let mut findings = Vec::new();
        let ours = ["crate", "super", "self", "dinkster_models", "dinkster_ffi"];
        for path in &self.unmanaged {
            let Some(file) = self.files.iter().find(|file| &file.path == path) else {
                findings.push(Finding {
                    file: path.clone(),
                    line: 0,
                    what: "is named unmanaged but is not a compiled port file".into(),
                });
                continue;
            };
            for block in impl_blocks(&file.text) {
                if MANAGED_PORTS.contains(&block.type_name.as_str()) {
                    findings.push(Finding {
                        file: path.clone(),
                        line: line_of(&file.text, block.at),
                        what: format!("holds the managed port {}", block.type_name),
                    });
                }
            }
            let stem = Path::new(path)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let module = if stem == "mod" {
                Path::new(path)
                    .parent()
                    .unwrap()
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            } else {
                stem
            };
            for user in self.managed_files() {
                let bytes = user.text.as_bytes();
                for at in occurrences(&user.text, &module) {
                    let after = skip_space(bytes, at + module.len());
                    let imported = user.text[..at].trim_end().ends_with("::")
                        || user.text[after..].starts_with("::");
                    if !imported {
                        continue;
                    }
                    // The path this name ends: `crate::wan`, `dinkster_nn::llm`, or bare.
                    let mut start = at;
                    while start >= 2 && &user.text[start - 2..start] == "::" {
                        let head = bytes[..start - 2]
                            .iter()
                            .rev()
                            .take_while(|&&b| is_ident(b))
                            .count();
                        start -= 2 + head;
                    }
                    let first = ident_at(&user.text, start);
                    if start == at || ours.contains(&first) {
                        findings.push(Finding {
                            file: user.path.clone(),
                            line: line_of(&user.text, at),
                            what: format!("names the unmanaged module {module} ({path})"),
                        });
                    }
                }
            }
        }
        findings.sort();
        findings.dedup();
        findings
    }
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn census() -> Census {
    Census::of(&workspace(), UNMANAGED_MODULES)
}

#[test]
fn the_census_reads_the_ports_and_the_memory_api_it_judges_them_by() {
    let census = census();
    let models = census.managed_models();
    for port in MANAGED_PORTS {
        let found = models.iter().find(|(name, ..)| name == port);
        let (_, file, line, inherited) = found.unwrap_or_else(|| panic!("{port} was not found"));
        assert!(
            inherited.is_empty(),
            "{port} at {file}:{line} inherits {inherited:?}"
        );
    }
    let allocator = |ty: &str, function: &str| {
        census
            .api
            .raw_allocators
            .contains(&(ty.to_string(), function.to_string()))
    };
    assert!(
        allocator("VmmAllocation", "alloc"),
        "{:?}",
        census.api.raw_allocators
    );
    assert!(
        allocator("PinnedHostBuffer", "alloc"),
        "{:?}",
        census.api.raw_allocators
    );
    assert!(
        census.api.budget_readers.contains("vram_budget_bytes"),
        "{:?}",
        census.api.budget_readers
    );
    let loaders = census.weight_loading_exports();
    for name in [
        "dk_flux_sampler_create",
        "dk_mgpu_diffusion_engine_create_with_adapters",
        "dk_wan_sampler_create",
        "dk_wan_video_vae_create",
        "dk_managed_wan_sampler_create",
        "dk_managed_qwen_image_sampler_create",
        "dk_managed_qwen_image_text_encoder_create",
    ] {
        assert!(
            loaders.iter().any(|(export, ..)| export == name),
            "{name} was not found"
        );
    }
    let compiled = |path: &str| census.files.iter().any(|file| file.path == path);
    assert!(compiled("crates/dinkster-models/src/minimax_h3.rs"));
    assert!(compiled("crates/dinkster-models/src/flux.rs"));
    assert!(compiled("crates/dinkster-ffi/src/host_admission.rs"));
    for port_file in [
        "crates/dinkster-models/src/wan.rs",
        "crates/dinkster-models/src/wan_vae.rs",
        "crates/dinkster-models/src/qwen_image.rs",
        "crates/dinkster-models/src/qwen_image_text.rs",
        "crates/dinkster-ffi/src/wan.rs",
        "crates/dinkster-ffi/src/wan_vae.rs",
        "crates/dinkster-ffi/src/qwen_image.rs",
    ] {
        assert!(compiled(port_file), "{port_file} is not read");
    }
    // The test double of the engine's own tests is not a port.
    assert!(!compiled(
        "crates/dinkster-models/src/unified/multigpu/tests.rs"
    ));
    assert!(!models.iter().any(|(name, ..)| name == "Rank"));
}

#[test]
fn every_managed_model_states_its_weight_owners_and_idle_scratch() {
    let findings = census().undeclared_resources();
    assert!(findings.is_empty(), "{}", report(&findings));
}

#[test]
fn port_code_takes_memory_only_from_the_shared_arena_and_workspace() {
    let findings = census().raw_allocations();
    assert!(findings.is_empty(), "{}", report(&findings));
}

#[test]
fn models_do_no_arithmetic_on_memory_budgets_and_fix_no_reserves() {
    let findings = census().budget_arithmetic();
    assert!(findings.is_empty(), "{}", report(&findings));
}

#[test]
fn every_export_that_opens_weights_carries_the_calls_admission() {
    let findings = census().unadmitted_loads();
    assert!(findings.is_empty(), "{}", report(&findings));
}

/// The exports among `exports` that `acceptance`, the source of the tests that call
/// exports, does not name.
fn uncalled(exports: &[(String, String, usize)], acceptance: &str) -> Vec<String> {
    exports
        .iter()
        .filter(|(name, ..)| !acceptance.contains(&format!("\"{name}\"")))
        .map(|(name, file, line)| format!("{file}:{line}: {name}"))
        .collect()
}

#[test]
fn every_export_that_opens_weights_is_called_by_the_acceptance_tests() {
    let exports: Vec<(String, String, usize)> = census()
        .weight_loading_exports()
        .into_iter()
        .map(|(name, file, line, _)| (name, file, line))
        .collect();
    let path = workspace().join("crates/dinkster-ffi/tests/managed_acceptance.rs");
    let acceptance = fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "{} exports open weights and no test calls them to see whether they refuse: \
             {} cannot be read ({error})",
            exports.len(),
            path.display()
        )
    });
    let uncalled = uncalled(&exports, &acceptance);
    assert!(
        uncalled.is_empty(),
        "opens weights and is called by no acceptance test: {uncalled:#?}"
    );
}

/// The exports a table of `acceptance` names: the `dk_` names between the table's
/// declaration and its end.
fn table(acceptance: &str, name: &str) -> BTreeSet<String> {
    let start = acceptance
        .find(&format!("const {name}:"))
        .unwrap_or_else(|| panic!("the acceptance tests have no table {name}"));
    let body = &acceptance[start..];
    let body = &body[..body.find("];").expect("a table ends")];
    body.split("\"dk_")
        .skip(1)
        .map(|rest| format!("dk_{}", &rest[..rest.find('"').expect("a name ends")]))
        .collect()
}

/// Loads without a grant that no signature shows: the export takes no path and reads
/// the checkpoint its engine was loaded from. The census cannot find such an export, so
/// each is named here and has to be an export on an engine loaded without a grant that
/// asks whether a managed call is open.
const LOADS_THAT_TAKE_NO_PATH: &[&str] = &["dk_h3_clear_static_lora_merge"];

/// Every export that opens weights with no grant: those whose signatures show it, and
/// `LOADS_THAT_TAKE_NO_PATH`.
fn loads_without_a_grant(census: &Census) -> BTreeSet<String> {
    let asking: BTreeSet<String> = census
        .exports_checking(&census.ungranted_handles(), OPEN_CALL_CHECKS)
        .into_iter()
        .filter(|(.., asks)| *asks)
        .map(|(name, ..)| name)
        .collect();
    let mut loads: BTreeSet<String> = census
        .weight_loading_exports()
        .into_iter()
        .filter(|(.., admitted)| !admitted)
        .map(|(name, ..)| name)
        .collect();
    for name in LOADS_THAT_TAKE_NO_PATH {
        assert!(
            asking.contains(*name),
            "{name} is no export on an engine loaded without a grant that asks about an \
             open call"
        );
        assert!(
            loads.insert(name.to_string()),
            "{name} takes a path and is found without being named"
        );
    }
    loads
}

/// The whole inventory of exports that open weights, in two kinds that are judged
/// differently and never as each other. An export that takes a grant number is a managed
/// path: the acceptance tests call it with numbers that authorize nothing. An export
/// that takes none is a legacy path of a family that is not ported: the acceptance tests
/// call it on devices under managed execution, where it has to refuse. What an export's
/// signature says is only how it is sorted here; whether it checks is seen by calling it.
#[test]
fn every_export_that_opens_weights_is_judged_as_a_managed_path_or_as_a_legacy_one() {
    let path = workspace().join("crates/dinkster-ffi/tests/managed_acceptance.rs");
    let acceptance = fs::read_to_string(&path).unwrap();
    let judged = |tables: &[&str]| -> BTreeSet<String> {
        tables
            .iter()
            .flat_map(|name| table(&acceptance, name))
            .collect()
    };
    let managed: BTreeSet<String> = census()
        .weight_loading_exports()
        .into_iter()
        .filter(|(.., admitted)| *admitted)
        .map(|(name, ..)| name)
        .collect();
    assert_eq!(
        managed,
        judged(&["LOADS_UNDER_A_GRANT"]),
        "exports that take a grant number, against those judged as managed paths"
    );
    assert_eq!(
        loads_without_a_grant(&census()),
        judged(&[
            "LOADS_WITHOUT_A_GRANT",
            "LOADS_WITHOUT_A_GRANT_ON_GPUS",
            "LOADS_ON_THEIR_OWN_BACKENDS",
            "ADDS_TO_A_LOADED_ENGINE",
            "NOT_CALLED",
        ]),
        "exports that take no grant, against those judged as legacy paths"
    );
}

/// What the list in `tests/support/ungranted.rs` says a managed call loads in place of
/// one load without a grant.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ListedAs {
    Export(String),
    NewerStages,
    Unported,
}

/// The two lists of `tests/support/ungranted.rs` as written in `text`: each load without
/// a grant with what stands in its place, and the loads under a grant that stand in
/// place of none. A file without the second list names none.
fn shared_lists(text: &str) -> (Vec<(String, ListedAs)>, BTreeSet<String>) {
    let table = |name: &str| -> Option<&str> {
        let table = &text[text.find(&format!("const {name}"))?..];
        Some(&table[..table.find("];").expect("a list ends")])
    };
    let names = |table: &str| -> Vec<(usize, String)> {
        table
            .match_indices("\"dk_")
            .map(|(at, _)| {
                let name = &table[at + 1..];
                (at, name[..name.find('"').expect("a name ends")].to_string())
            })
            .collect()
    };
    let without = table("LOADS_WITHOUT_A_GRANT").expect("the list of loads without a grant");
    let mut loads: Vec<(String, ListedAs)> = Vec::new();
    for (at, name) in names(without) {
        // A name inside `Export(..)` is the managed form of the entry before it.
        if without[..at].trim_end().ends_with("Export(") {
            loads.last_mut().expect("an entry before its form").1 = ListedAs::Export(name);
            continue;
        }
        let rest = &without[at + name.len() + 2..];
        let form =
            rest[..rest.find(')').expect("an entry ends")].trim_start_matches([',', ' ', '\n']);
        loads.push((
            name,
            match form.trim() {
                "NewerStages" => ListedAs::NewerStages,
                "Unported" => ListedAs::Unported,
                other => {
                    assert!(other.starts_with("Export("), "unread form {other:?}");
                    ListedAs::Export(String::new())
                }
            },
        ));
    }
    let alone = names(table("LOADS_UNDER_A_GRANT_ALONE").unwrap_or_default())
        .into_iter()
        .map(|(_, name)| name)
        .collect();
    (loads, alone)
}

fn shared_list_file() -> String {
    let path = workspace().join("crates/dinkster-ffi/tests/support/ungranted.rs");
    fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{} cannot be read: {error}", path.display()))
}

/// The managed execution tests keep a list of every export that opens weights with no
/// grant and call each one by name (`tests/support/ungranted.rs`). The census finds the
/// same exports from their signatures and from `LOADS_THAT_TAKE_NO_PATH`, so an export
/// added to the source is in neither until it is listed, and one listed there is called
/// there.
#[test]
fn the_exports_that_open_weights_with_no_grant_are_the_ones_the_shared_list_names() {
    let (loads, _) = shared_lists(&shared_list_file());
    let listed: BTreeSet<String> = loads.into_iter().map(|(name, _)| name).collect();
    assert_eq!(
        loads_without_a_grant(&census()),
        listed,
        "exports the census finds, against those the list names"
    );
}

/// The same for the loads under a grant: the census finds every export that opens
/// weights and takes a grant number, and the list names each one, as the managed form
/// of a load without a grant or as a stage that loads under a grant alone, and names
/// none twice. The managed execution tests call the ones the list names.
#[test]
fn the_exports_that_open_weights_under_a_grant_are_the_ones_the_shared_list_names() {
    let (loads, alone) = shared_lists(&shared_list_file());
    let in_place: Vec<String> = loads
        .into_iter()
        .filter_map(|(_, form)| match form {
            ListedAs::Export(name) => Some(name),
            _ => None,
        })
        .collect();
    let mut listed: BTreeSet<String> = in_place.iter().cloned().collect();
    assert_eq!(
        listed.len(),
        in_place.len(),
        "a managed form is listed twice: {in_place:?}"
    );
    for name in &alone {
        assert!(listed.insert(name.clone()), "{name} is in both lists");
    }
    let found: BTreeSet<String> = census()
        .weight_loading_exports()
        .into_iter()
        .filter(|(.., admitted)| *admitted)
        .map(|(name, ..)| name)
        .collect();
    assert_eq!(
        found, listed,
        "exports the census finds, against those the lists name"
    );
}

/// The families a managed call samples, by the name of the export that loads the sampler
/// of each under a grant, and the word a load of the same family carries in its own name.
const SAMPLED_UNDER_A_GRANT: &[(&str, &[&str])] = &[
    ("dk_managed_flux_sampler_create", &["_flux_"]),
    ("dk_managed_h3_sampler_create", &["_h3_"]),
    ("dk_managed_wan_sampler_create", &["_wan_"]),
    ("dk_managed_qwen_image_sampler_create", &["_qwen_image_"]),
];

/// Entries of `loads` listed as having no managed form whose name carries the word of a
/// family that `samplers` shows a managed call samples.
fn listed_as_unported_with_a_managed_family(
    loads: &[(String, ListedAs)],
    samplers: &BTreeSet<String>,
) -> Vec<String> {
    loads
        .iter()
        .filter(|(_, form)| *form == ListedAs::Unported)
        .filter_map(|(name, _)| {
            let (sampler, _) = SAMPLED_UNDER_A_GRANT.iter().find(|(sampler, words)| {
                samplers.contains(*sampler) && words.iter().any(|word| name.contains(word))
            })?;
            Some(format!(
                "{name} is listed as of a family with no managed form, and {sampler} loads that family's sampler under a grant"
            ))
        })
        .collect()
}

/// A load without a grant is listed as `Unported` only while no managed call runs its
/// family. Once a family has a sampler that loads under a grant, its older ways in are
/// older ways into a managed family. A diagnostic by name: it reads the word a load
/// carries, and every sampler the lists name has to be one whose word is known here.
#[test]
fn no_load_of_a_family_a_managed_call_samples_is_listed_as_unported() {
    let (loads, alone) = shared_lists(&shared_list_file());
    let mut managed: BTreeSet<String> = alone;
    managed.extend(loads.iter().filter_map(|(_, form)| match form {
        ListedAs::Export(name) => Some(name.clone()),
        _ => None,
    }));
    let samplers: BTreeSet<String> = managed
        .into_iter()
        .filter(|name| name.ends_with("_sampler_create"))
        .collect();
    let known: BTreeSet<String> = SAMPLED_UNDER_A_GRANT
        .iter()
        .map(|(sampler, _)| sampler.to_string())
        .collect();
    assert_eq!(
        samplers, known,
        "the samplers the lists name, against those known here"
    );
    let findings = listed_as_unported_with_a_managed_family(&loads, &samplers);
    assert!(findings.is_empty(), "{findings:#?}");
}

#[test]
fn the_shared_lists_are_read_as_written_and_a_stale_unported_entry_is_reported() {
    let (loads, alone) = shared_lists(
        r#"
pub const LOADS_WITHOUT_A_GRANT: &[(&str, ManagedForm)] = &[
    ("dk_wan_sampler_create", Export("dk_managed_wan_sampler_create")),
    (
        "dk_flux_sampler_create",
        Export("dk_managed_flux_sampler_create"),
    ),
    ("dk_flux_engine_create", NewerStages),
    ("dk_wan_engine_create", Unported),
    ("dk_mgpu_wan_engine_create", Unported),
    ("dk_unet_engine_create", Unported),
    ("dk_qwen_image_engine_create", Unported),
];

pub const LOADS_UNDER_A_GRANT_ALONE: &[&str] = &[
    "dk_managed_qwen_image_sampler_create",
];
pub const AFTER: &[&str] = &["dk_not_in_a_list"];
"#,
    );
    assert_eq!(
        loads[..3],
        [
            (
                "dk_wan_sampler_create".to_string(),
                ListedAs::Export("dk_managed_wan_sampler_create".into())
            ),
            (
                "dk_flux_sampler_create".to_string(),
                ListedAs::Export("dk_managed_flux_sampler_create".into())
            ),
            ("dk_flux_engine_create".to_string(), ListedAs::NewerStages),
        ]
    );
    assert_eq!(loads.len(), 7);
    assert_eq!(
        alone.iter().collect::<Vec<_>>(),
        ["dk_managed_qwen_image_sampler_create"]
    );
    let samplers: BTreeSet<String> = [
        "dk_managed_wan_sampler_create",
        "dk_managed_flux_sampler_create",
        "dk_managed_qwen_image_sampler_create",
    ]
    .map(String::from)
    .into();
    let findings = listed_as_unported_with_a_managed_family(&loads, &samplers);
    assert_eq!(findings.len(), 3, "{findings:#?}");
    for (finding, name) in findings.iter().zip([
        "dk_wan_engine_create",
        "dk_mgpu_wan_engine_create",
        "dk_qwen_image_engine_create",
    ]) {
        assert!(finding.starts_with(name), "{finding}");
    }
    // Before a family has a sampler under a grant, its loads are unported.
    let before: BTreeSet<String> = ["dk_managed_flux_sampler_create".to_string()].into();
    assert_eq!(
        listed_as_unported_with_a_managed_family(&loads, &before),
        [""; 0]
    );
}

#[test]
fn a_table_of_the_acceptance_tests_is_read_to_its_end_and_no_further() {
    let acceptance = r#"
const FIRST: &[(&str, Load)] = &[
    ("dk_one_create", load!(|g, b, p| dk_one_create(b, c("[]").as_ptr(), p))),
    (
        "dk_two_create",
        load!(|g, b, p| dk_two_create(g, b, p)),
    ),
];
const SECOND: &[(&str, &str)] = &[("dk_three", "is not called")];
"#;
    let names = |table: BTreeSet<String>| table.into_iter().collect::<Vec<_>>();
    assert_eq!(
        names(table(acceptance, "FIRST")),
        ["dk_one_create", "dk_two_create"]
    );
    assert_eq!(names(table(acceptance, "SECOND")), ["dk_three"]);
}

#[test]
fn an_export_the_acceptance_tests_do_not_name_is_reported() {
    let exports = [
        ("dk_called_create".to_string(), "a.rs".to_string(), 3),
        ("dk_called".to_string(), "a.rs".to_string(), 9),
    ];
    // A longer name that contains a shorter one does not stand in for it.
    let acceptance = r#"("dk_called_create", load!(|g, b, p| dk_called_create(b, p)))"#;
    assert_eq!(uncalled(&exports, acceptance), ["a.rs:9: dk_called"]);
}

/// An export a macro defines is spelled nowhere as `fn dk_...`. The census reads it where
/// the macro is invoked, under the name and handle type the invocation gives it, and the
/// lines after the invocation keep their numbers.
#[test]
fn an_export_a_macro_defines_is_read_under_the_name_its_invocation_gives_it() {
    let source = r#"
macro_rules! impl_hooks {
    ($handle:ty, $attach:ident, $clear:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $attach(h: *mut $handle, hooks_json: *const c_char) -> i32 {
            0
        }
        #[no_mangle]
        pub unsafe extern "C" fn $clear(h: *mut $handle) {}
    };
}
impl_hooks!(
    DkNewHandle,
    dk_new_attach_adapter_hooks,
    dk_new_clear_adapter_hooks
);
pub unsafe extern "C" fn dk_after(h: *mut DkNewHandle) {}
"#;
    let read = |text: &str| -> Vec<(String, Vec<String>, usize)> {
        exports(text)
            .into_iter()
            .filter(|export| export.name.starts_with("dk_"))
            .map(|export| (export.name, export.parameters, line_of(text, export.at)))
            .collect()
    };
    let as_written = production_text(source);
    let handle = || "h: *mut DkNewHandle".to_string();
    assert_eq!(
        read(&as_written),
        [("dk_after".to_string(), vec![handle()], 17)]
    );
    assert_eq!(
        read(&with_export_macros_written_out(&as_written)),
        [
            (
                "dk_new_attach_adapter_hooks".to_string(),
                vec![handle(), "hooks_json: *const c_char".to_string()],
                12
            ),
            ("dk_new_clear_adapter_hooks".to_string(), vec![handle()], 12),
            ("dk_after".to_string(), vec![handle()], 17),
        ]
    );
}

/// A handle a managed load returns outlives the call that loaded it, so every later
/// export on it either answers to the worker's grants or is listed, with what it does, as
/// needing none. What a body spells is only how it is sorted here; whether it
/// refuses is seen by calling it, in `managed_acceptance.rs`.
#[test]
fn every_export_on_a_managed_handle_answers_to_a_grant_or_is_listed_as_needing_none() {
    let census = census();
    let findings = census.ungoverned_exports(&census.managed_handles(), NEEDS_NO_GRANT);
    assert!(findings.is_empty(), "{}", report(&findings));
}

#[test]
fn the_census_reads_the_handles_managed_loads_return_and_the_exports_that_take_them() {
    let census = census();
    let handles = census.managed_handles();
    for handle in ["DkDiffusionHandle", "DkVaeEngineHandle"] {
        assert!(
            handles.contains(handle),
            "{handle} is not among {handles:?}"
        );
    }
    // The backend a load is given is not what it leaves loaded.
    assert!(!handles.contains("DkBackendHandle"), "{handles:?}");
    let exports = census.exports_on(&handles);
    let answers = |name: &str| {
        exports
            .iter()
            .find(|(export, ..)| export == name)
            .unwrap_or_else(|| panic!("{name} was not found on a managed handle"))
            .4
    };
    // By a check in its own body, through a function of the crate, through another
    // export, by refusing beside grants, and by the number it takes.
    assert!(answers("dk_flux_vae_decode_f32"));
    assert!(answers("dk_flux_sample_f32_v2"));
    assert!(answers("dk_minimax_video_vae_encode_frame_f32"));
    assert!(answers("dk_vae_encode_host_f32"));
    assert!(answers("dk_managed_diffusion_add_replica"));
    // The exports of the Wan and Qwen-Image ports that start work on a model.
    for starts_work in [
        "dk_wan_sample_f32",
        "dk_wan_text_encode",
        "dk_wan_video_vae_decode_f32",
        "dk_qwen_image_sample_f32",
        "dk_qwen_image_text_encode",
    ] {
        assert!(answers(starts_work), "{starts_work}");
    }
    assert!(!answers("dk_vae_engine_destroy"));
    let unanswering = exports.iter().filter(|(.., answers)| !answers).count();
    let named: usize = NEEDS_NO_GRANT.iter().map(|(_, names)| names.len()).sum();
    assert_eq!(
        (exports.len(), unanswering, named),
        (87, 51, 51),
        "exports on managed handles, those that answer to no grant, and those named"
    );
}

/// A model loaded without a grant belongs to a direct caller. While a managed call is
/// open in the process, new work on it takes memory no grant counted, so every export
/// that takes such an engine either asks whether a call is open before it starts, or is
/// listed, with what it does, as needing no check. A diagnostic: it sorts exports by what
/// their bodies spell, and whether one refuses is seen by calling it.
#[test]
fn every_export_on_an_engine_loaded_without_a_grant_asks_about_an_open_call_or_is_listed() {
    let findings = census().exports_that_do_not_ask(NEEDS_NO_OPEN_CALL_CHECK);
    assert!(findings.is_empty(), "{}", report(&findings));
}

/// What is wrong on `path` in `text`, the production text of its file. Of the functions
/// with the path's name, each that takes one of the path's steps has to ask first, and
/// one of them has to take such a step, or the path names nothing the file does.
fn off_a_device_unasked(path: &PathOffADevice, text: &str) -> Vec<String> {
    let PathOffADevice {
        file,
        function,
        asks,
        then,
        ..
    } = path;
    let mut wrong = Vec::new();
    let mut steps = 0;
    for (_, body) in functions(text)
        .into_iter()
        .filter(|(name, _)| name == function)
    {
        let Some((step, at)) = then
            .iter()
            .filter_map(|step| body.find(step).map(|at| (step, at)))
            .min_by_key(|&(_, at)| at)
        else {
            continue;
        };
        steps += 1;
        match body.find(asks) {
            Some(asked) if asked < at => {}
            Some(_) => wrong.push(format!(
                "`{function}` in {file} asks `{asks}` only after `{step}`"
            )),
            None => wrong.push(format!(
                "`{function}` in {file} does not ask `{asks}` before `{step}`"
            )),
        }
    }
    if steps == 0 {
        wrong.push(format!(
            "{file} has no function `{function}` that takes any of {then:?}"
        ));
    }
    wrong
}

/// The functions in `text`, the production text of the store `file`, that copy from a
/// device to the host without asking first, are no path in `paths` and are not listed
/// in `need_not`.
fn copies_that_do_not_ask(
    file: &str,
    text: &str,
    paths: &[PathOffADevice],
    need_not: &[&str],
) -> Vec<String> {
    let mut wrong = Vec::new();
    for (name, body) in functions(text) {
        let Some(at) = COPIES_OFF_A_DEVICE
            .iter()
            .filter_map(|copy| body.find(copy))
            .min()
        else {
            continue;
        };
        let is_path = paths
            .iter()
            .any(|path| path.file == file && path.function == name);
        let asked = body
            .find(UNCOUNTED_COPY_CHECK)
            .is_some_and(|asked| asked < at);
        if !is_path && !asked && !need_not.contains(&name) {
            wrong.push(format!(
                "`{name}` in {file} copies from a device to the host, does not ask \
                 `{UNCOUNTED_COPY_CHECK}` first and is not listed as needing not to"
            ));
        }
    }
    wrong
}

/// The production text of every file of the stores, by its path in the workspace.
fn stores() -> Vec<(String, String)> {
    let mut files: Vec<PathBuf> = fs::read_dir(workspace().join(STORES))
        .unwrap_or_else(|error| panic!("{STORES} cannot be read: {error}"))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
        .collect();
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("{} cannot be read: {error}", path.display()));
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (format!("{STORES}/{name}"), production_text(&source))
        })
        .collect()
}

/// A park gives device memory back, which a managed call may do with its own models at
/// any time, and a park that copies nothing is allowed beside an open call. On a direct
/// caller's model it can also copy weights to the host that no admission counted. The
/// exports that park ask nothing, so the shared paths the weights leave through ask:
/// the mirror of a store that is not paged, the blocks of an arena with those a merge
/// changed, the blocks left to their checkpoint, the part of an arena that gives way,
/// and the stem. Each asks before it takes host memory or gives anything up. A
/// diagnostic that the checks are still spelled where the weights leave and in that
/// order: what a park takes beside an open call, and what a refused one leaves, is
/// seen by calling it.
#[test]
fn every_path_weights_leave_a_device_through_asks_before_it_copies_or_gives_up() {
    let stores = stores();
    let mut wrong = Vec::new();
    for path in PATHS_OFF_A_DEVICE {
        match stores.iter().find(|(file, _)| file == path.file) {
            Some((_, text)) => wrong.extend(off_a_device_unasked(path, text)),
            None => wrong.push(format!(
                "{} is no file of the stores, for {}",
                path.file, path.leaves
            )),
        }
    }
    for (counted, file, function, names) in WHAT_A_PARK_WOULD_COPY {
        let bodies: Vec<&str> = stores
            .iter()
            .filter(|(store, _)| store == file)
            .flat_map(|(_, text)| functions(text))
            .filter(|(name, _)| name == function)
            .map(|(_, body)| body)
            .collect();
        for name in *names {
            if !bodies.iter().any(|body| body.contains(name)) {
                wrong.push(format!(
                    "`{function}` in {file} does not name `{name}`, for {counted}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A store that copies weights from a device to the host on a path of its own would be
/// seen by none of the checks above. Every function of the stores that makes such a
/// copy is one of those paths, asks first itself, or is listed with why it need not.
#[test]
fn every_copy_a_store_makes_from_a_device_to_the_host_asks_first_or_is_listed() {
    let need_not: Vec<&str> = COPIES_THAT_NEED_NOT_ASK
        .iter()
        .flat_map(|(_, names)| names.iter().copied())
        .collect();
    let stores = stores();
    let mut wrong = Vec::new();
    let mut copying = BTreeSet::new();
    for (file, text) in &stores {
        wrong.extend(copies_that_do_not_ask(
            file,
            text,
            PATHS_OFF_A_DEVICE,
            &need_not,
        ));
        for (name, body) in functions(text) {
            if COPIES_OFF_A_DEVICE.iter().any(|copy| body.contains(copy)) {
                copying.insert(name);
            }
        }
    }
    for name in need_not {
        if !copying.contains(name) {
            wrong.push(format!(
                "`{name}` is listed as needing not to ask and copies nothing from a device"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

const A_STORE_OF_ITS_OWN: &str = r#"
    impl Cache {
        // Asks before it takes anything.
        fn park(&mut self) -> Result<usize> {
            if host_copy_is_uncounted(&self.backend) {
                return Err(UncountedHostCopy { bytes: self.len }.into());
            }
            let mut buf = PinnedHostBuffer::alloc_huge_unpinned(self.len)?;
            self.range.copy_to_host(0, buf.as_mut_slice(), self.stream, false)?;
            Ok(self.range.unmap_all())
        }
        // Asks once the copy is made.
        fn evict(&mut self) -> Result<usize> {
            let mut buf = PinnedHostBuffer::alloc_huge_unpinned(self.len)?;
            self.range.copy_to_host(0, buf.as_mut_slice(), self.stream, false)?;
            if host_copy_is_uncounted(&self.backend) {
                return Err(UncountedHostCopy { bytes: self.len }.into());
            }
            Ok(self.range.unmap_all())
        }
        // Does not ask.
        fn spill(&mut self) -> Result<()> {
            self.mirror.copy_from_vmm(0, self.len, &self.blocks, 0, self.stream)
        }
        // Copies what a pass computed, which is no weight.
        fn read_result(&self, out: &mut [u8]) -> Result<()> {
            self.out.copy_to_host_sync(0, out)
        }
        fn len(&self) -> usize { self.len }
    }
"#;

#[test]
fn a_store_that_copies_off_a_device_on_a_path_of_its_own_is_reported() {
    let file = "crates/dinkster-nn/src/new_store.rs";
    let text = production_text(A_STORE_OF_ITS_OWN);
    let path = |function: &'static str| PathOffADevice {
        leaves: "what the cache holds",
        file,
        function,
        asks: UNCOUNTED_COPY_CHECK,
        then: &[
            "alloc_huge_unpinned(",
            "copy_to_host(",
            "copy_from_vmm(",
            "unmap_all(",
        ],
    };
    assert_eq!(off_a_device_unasked(&path("park"), &text), [""; 0]);
    assert_eq!(
        off_a_device_unasked(&path("evict"), &text),
        [format!(
            "`evict` in {file} asks `host_copy_is_uncounted(` only after `alloc_huge_unpinned(`"
        )]
    );
    assert_eq!(
        off_a_device_unasked(&path("spill"), &text),
        [format!(
            "`spill` in {file} does not ask `host_copy_is_uncounted(` before `copy_from_vmm(`"
        )]
    );
    assert_eq!(
        off_a_device_unasked(&path("len"), &text),
        [format!(
            "{file} has no function `len` that takes any of {:?}",
            path("len").then
        )]
    );

    // With no path named, each copy answers for itself.
    let unasked = |name: &str| {
        format!(
            "`{name}` in {file} copies from a device to the host, does not ask \
             `host_copy_is_uncounted(` first and is not listed as needing not to"
        )
    };
    assert_eq!(
        copies_that_do_not_ask(file, &text, &[], &[]),
        [unasked("evict"), unasked("spill"), unasked("read_result")]
    );
    assert_eq!(
        copies_that_do_not_ask(file, &text, &[path("evict")], &["read_result"]),
        [unasked("spill")]
    );
}

/// The method a stage is parked by, in every crate.
const PARK_OF_A_STAGE: &str = "park_to_host";

/// The crates a stage is parked from in a process where a managed call can be open.
const PARKS_BESIDE_MANAGED_CALLS: &[&str] = &[
    "crates/dinkster-nn",
    "crates/dinkster-models",
    "crates/dinkster-ffi",
];

/// A crate that parks stages in a process of its own, with what its text would name to
/// open a managed call there. While it names none of them, no park of its stages leaves
/// a store on its device, and a park it skips for a parked stage had nothing to take.
const PARKS_WITH_NO_MANAGED_CALL: (&str, &[&str]) = (
    "crates/dinkster-cli",
    &["ManagedGrant", "open_managed_grant", "dinkster_ffi"],
);

/// The functions that park a stage to resume it at once in less room, by name. Such a
/// function is no park for its caller: it passes a parked stage by, which stays as its
/// park left it, and is held to resuming after its park.
const PARKS_TO_RESUME_AT_ONCE: &[&str] = &["govern_vram_pressure"];

/// How a stage is put back on its device after a park.
const RESUME_OF_A_STAGE: &str = ".resume_on_gpu(";

/// Each `if` in `body`: where it starts, its condition and its block.
fn conditionals(body: &str) -> Vec<(usize, &str, &str)> {
    occurrences(body, "if")
        .filter_map(|at| {
            let (open, close) = body_of(body.as_bytes(), at + 2)?;
            Some((at, &body[at + 2..open], &body[open..close]))
        })
        .collect()
}

/// Where `text`, the production text of `file`, keeps a park from running because its
/// stage is parked already. A condition asks that by the trait's `is_parked` or by a
/// flag named `parked`. Reported are a park that branches on it, an `if` on it with
/// the park in its block, and an `if` on it that leaves its function or its loop before
/// a park further down. A function named in `to_resume_at_once` may leave so, and is
/// reported when it does not resume after its park.
fn parks_kept_from_a_parked_stage(
    file: &str,
    text: &str,
    to_resume_at_once: &[&str],
) -> Vec<String> {
    let park = format!(".{PARK_OF_A_STAGE}(");
    let asks_whether_parked = |condition: &str| {
        ["is_parked", "parked"]
            .iter()
            .any(|asked| occurrences(condition, asked).next().is_some())
    };
    let leaves = |block: &str| {
        ["return", "continue", "break"]
            .iter()
            .any(|leave| occurrences(block, leave).next().is_some())
    };
    let mut wrong = Vec::new();
    for (name, body) in functions(text) {
        let last_park = body.rfind(&park);
        let resumes_at_once = to_resume_at_once.contains(&name);
        if resumes_at_once
            && !last_park.is_some_and(|park| body[park..].contains(RESUME_OF_A_STAGE))
        {
            wrong.push(format!(
                "`{name}` in {file} is listed as parking a stage to resume it at once and \
                 does not resume after a park"
            ));
        }
        for (at, condition, block) in conditionals(body) {
            if !asks_whether_parked(condition) {
                continue;
            }
            let condition = condition.trim();
            if name == PARK_OF_A_STAGE {
                wrong.push(format!(
                    "`{name}` in {file} branches on `{condition}`: a park runs whenever it is asked"
                ));
            } else if block.contains(&park) {
                wrong.push(format!(
                    "`{name}` in {file} parks a stage only where `{condition}`"
                ));
            } else if last_park.is_some_and(|park| at < park) && leaves(block) && !resumes_at_once {
                wrong.push(format!(
                    "`{name}` in {file} leaves where `{condition}`, before it parks a stage"
                ));
            }
        }
    }
    wrong
}

/// Beside an open managed call a park can leave a store of weights on its device, and
/// its stage is parked all the same. The next park has to take off what stayed with no
/// resume in between, so a park runs whenever it is asked: no `park_to_host` returns
/// early for a stage that is parked, and nothing that parks stages passes a parked one
/// by. A diagnostic that the contract `ParkableStage::park_to_host` states is still
/// spelled that way in every stage and every caller; what a second park takes off a
/// device is seen by calling it on one.
///
/// The command line server parks its stages in a process that opens no managed call,
/// and is read only once it names something that would open one.
#[test]
fn a_park_is_asked_of_a_parked_stage_too() {
    let root = workspace();
    let mut wrong = Vec::new();
    let mut parks = 0;
    for krate in PARKS_BESIDE_MANAGED_CALLS {
        for file in production_files(&root, krate) {
            parks += functions(&file.text)
                .iter()
                .filter(|(name, _)| *name == PARK_OF_A_STAGE)
                .count();
            wrong.extend(parks_kept_from_a_parked_stage(
                &file.path,
                &file.text,
                PARKS_TO_RESUME_AT_ONCE,
            ));
        }
    }
    assert!(parks > 0, "the rule read no `{PARK_OF_A_STAGE}`");

    let (alone, opens_a_call) = PARKS_WITH_NO_MANAGED_CALL;
    let files = production_files(&root, alone);
    assert!(!files.is_empty(), "{alone} has no production files");
    let named: Vec<String> = files
        .iter()
        .flat_map(|file| {
            opens_a_call
                .iter()
                .filter(|name| occurrences(&file.text, name).next().is_some())
                .map(|name| format!("{} names `{name}`", file.path))
        })
        .collect();
    if !named.is_empty() {
        wrong.extend(named);
        for file in &files {
            wrong.extend(parks_kept_from_a_parked_stage(
                &file.path,
                &file.text,
                PARKS_TO_RESUME_AT_ONCE,
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} found:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

const PARKS_OF_NEW_STAGES: &str = r#"
    impl ParkableStage for SkipsItself {
        fn park_to_host(&mut self) -> Result<usize> {
            if self.parked {
                return Ok(0);
            }
            self.parked = true;
            self.store.park()
        }
    }
    impl ParkableStage for WrapsItself {
        fn park_to_host(&mut self) -> Result<usize> {
            let mut freed = 0;
            if !self.is_parked() {
                freed += self.store.park()?;
            }
            Ok(freed)
        }
    }
    impl ParkableStage for AskedAgain {
        fn park_to_host(&mut self) -> Result<usize> {
            let mut freed = self.scratch.release()?;
            if self.store.is_mapped() {
                freed += self.store.park()?;
            }
            self.parked = true;
            Ok(freed)
        }
    }
    impl Stages {
        fn park_others(&mut self, keep: &str) -> Result<usize> {
            let mut freed = 0;
            for (id, stage) in self.stages.iter_mut() {
                if id != keep && !stage.is_parked() {
                    freed += stage.park_to_host()?;
                }
            }
            Ok(freed)
        }
        fn park_all(&mut self) -> Result<usize> {
            let mut freed = 0;
            for stage in self.stages.values_mut() {
                if stage.is_parked() {
                    continue;
                }
                freed += stage.park_to_host()?;
            }
            Ok(freed)
        }
        fn park_each(&mut self, keep: &str) -> Result<usize> {
            let mut freed = 0;
            for (id, stage) in self.stages.iter_mut() {
                if id != keep {
                    freed += stage.park_to_host()?;
                }
            }
            Ok(freed)
        }
        // Asks whether a stage is parked to resume it, and parks another whatever it is.
        fn swap(&mut self, to: &str, from: &str) -> Result<usize> {
            if self.stages[to].is_parked() {
                self.stages[to].resume_on_gpu(0)?;
            }
            self.stages[from].park_to_host()
        }
        // Parks first, then asks.
        fn park_and_report(&mut self, id: &str) -> Result<usize> {
            let freed = self.stages[id].park_to_host()?;
            if !self.stages[id].is_parked() {
                return Err(anyhow!("not parked"));
            }
            Ok(freed)
        }
        // Parks a running stage to resume it at once in less room.
        fn shrink(&mut self, id: &str, room: usize) -> Result<usize> {
            if self.stages[id].is_parked() {
                return Ok(0);
            }
            let before = self.stages[id].park_to_host()?;
            Ok(before.saturating_sub(self.stages[id].resume_on_gpu(room)?))
        }
        // Passes a parked stage by and resumes nothing.
        fn drop_idle(&mut self, id: &str) -> Result<usize> {
            if self.stages[id].is_parked() {
                return Ok(0);
            }
            self.stages[id].park_to_host()
        }
    }
"#;

#[test]
fn a_park_kept_from_a_parked_stage_is_reported() {
    let file = "crates/dinkster-models/src/new_stage.rs";
    let text = production_text(PARKS_OF_NEW_STAGES);
    let whenever = "a park runs whenever it is asked";
    let kept = [
        format!("`park_to_host` in {file} branches on `self.parked`: {whenever}"),
        format!("`park_to_host` in {file} branches on `!self.is_parked()`: {whenever}"),
        format!(
            "`park_others` in {file} parks a stage only where `id != keep && !stage.is_parked()`"
        ),
        format!("`park_all` in {file} leaves where `stage.is_parked()`, before it parks a stage"),
    ];
    let leaves = |name: &str| {
        format!(
            "`{name}` in {file} leaves where `self.stages[id].is_parked()`, before it parks a stage"
        )
    };
    // With nothing listed, a function that parks to resume at once is reported as the
    // one that only parks is.
    let mut unlisted = kept.to_vec();
    unlisted.extend([leaves("shrink"), leaves("drop_idle")]);
    assert_eq!(parks_kept_from_a_parked_stage(file, &text, &[]), unlisted);
    // Listed, the one that resumes passes, and the one that does not is held to it.
    let mut listed = kept.to_vec();
    listed.push(format!(
        "`drop_idle` in {file} is listed as parking a stage to resume it at once and does \
         not resume after a park"
    ));
    assert_eq!(
        parks_kept_from_a_parked_stage(file, &text, &["shrink", "drop_idle"]),
        listed
    );
}

/// The methods a stage is parked by outside the stores: `ParkableStage::park_to_host`,
/// and `AtRest::park` for a stage a handle keeps.
const PARKS_OF_A_STAGE: &[&str] = &[PARK_OF_A_STAGE, "park"];

/// The crates that build stages over the stores of weights.
const STAGES_OVER_THE_STORES: &[&str] = &["crates/dinkster-models", "crates/dinkster-ffi"];

/// What the park of a stage does outside the stores, by kind, with the names it calls
/// for it. Its weights leave the device only by the first kind, where the stores ask
/// whether a copy to the host would be counted (`PATHS_OFF_A_DEVICE`). A name is listed
/// for what the parks that call it do with it today.
const WHAT_A_STAGES_PARK_CALLS: &[(&str, &[&str])] = &[
    (
        "parks a store of weights, or a stage it holds, which asks on its way off the device",
        &["park_to_pinned_host", "park", "park_to_host"],
    ),
    (
        "gives device memory back with nothing copied: scratch, caches and workspaces",
        &[
            "release",
            "unmap",
            "take",
            "clear",
            "leave_idle",
            "invalidate_graphs",
        ],
    ),
    (
        "waits for the device to finish what it was given",
        &["sync_compute", "sync_all"],
    ),
    (
        "counts the device memory it gave back",
        &["mapped_bytes", "mapped_vmm_bytes"],
    ),
    (
        "walks its parts or reads a field",
        &["iter_mut", "chain", "as_mut", "map_or", "as_path"],
    ),
];

/// Files the rule has to find a park in, by whose it is: the stages the acceptance tests
/// park beside an open call, and the stages of the Flux, Wan and Qwen-Image ports. They
/// are read by the same rule because they are parked by the same stores.
const STAGES_WHOSE_PARK_IS_READ: &[(&str, &str)] = &[
    (
        "crates/dinkster-models/src/autoencoder_kl.rs",
        "the decoder the acceptance tests park",
    ),
    (
        "crates/dinkster-models/src/text_encoders.rs",
        "the CLIP encoder the acceptance tests park, and the T5 encoder of Flux and Wan",
    ),
    ("crates/dinkster-models/src/flux.rs", "the Flux sampler"),
    ("crates/dinkster-models/src/wan.rs", "the Wan sampler"),
    ("crates/dinkster-models/src/wan_vae.rs", "the Wan VAE"),
    (
        "crates/dinkster-models/src/qwen_image.rs",
        "the Qwen-Image sampler",
    ),
    (
        "crates/dinkster-models/src/qwen_image_text.rs",
        "the Qwen-Image text encoder",
    ),
    (
        "crates/dinkster-models/src/qwen3_vl.rs",
        "the language model the Qwen-Image text encoder parks",
    ),
    (
        "crates/dinkster-ffi/src/wan.rs",
        "the Wan text encoder as its handle keeps it",
    ),
    (
        "crates/dinkster-models/src/unified/video_unet_av.rs",
        "the Wan sampler with its control models, as a rank parks it",
    ),
    (
        "crates/dinkster-models/src/unified/image_dit.rs",
        "the Flux and Qwen-Image samplers with their control models, as a rank parks them",
    ),
];

/// Words that stand before a parenthesis without calling anything.
const NOT_A_CALL: &[&str] = &[
    "let", "if", "match", "while", "for", "in", "return", "mut", "ref", "move", "as", "else",
];

/// Every name `body` calls, as a function or as a method. A type or a variant, which
/// starts with a capital, is not one.
fn every_call(body: &str) -> BTreeSet<&str> {
    let bytes = body.as_bytes();
    let mut names = BTreeSet::new();
    let mut j = 0;
    while j < bytes.len() {
        if !is_ident(bytes[j]) {
            j += 1;
            continue;
        }
        let name = ident_at(body, j);
        let after = skip_space(bytes, j + name.len());
        let lower = bytes[j].is_ascii_lowercase() || bytes[j] == b'_';
        if lower && bytes.get(after) == Some(&b'(') && !NOT_A_CALL.contains(&name) {
            names.insert(name);
        }
        j += name.len();
    }
    names
}

/// The parks of stages in `text`, the production text of a file: the method's name and
/// every name it calls.
fn parks_of_stages(text: &str) -> Vec<(&str, BTreeSet<&str>)> {
    functions(text)
        .into_iter()
        .filter(|(name, _)| PARKS_OF_A_STAGE.contains(name))
        .map(|(name, body)| (name, every_call(body)))
        .collect()
}

/// The calls the parks of stages in `text`, the production text of `file`, make that
/// `does` lists under no kind.
fn park_calls_of_no_listed_kind(file: &str, text: &str, does: &[(&str, &[&str])]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (park, calls) in parks_of_stages(text) {
        for call in calls {
            if !does.iter().any(|(_, names)| names.contains(&call)) {
                wrong.push(format!(
                    "`{park}` in {file} calls `{call}`, which is listed as nothing the park of \
                     a stage does"
                ));
            }
        }
    }
    wrong
}

/// Whether a park takes host memory no admission counted is asked in the stores, on the
/// paths weights leave a device through. A stage reaches those paths by parking its
/// stores, so a control that parks one stage beside an open call holds for every stage
/// whose own park adds only what copies nothing: scratch and caches given back, a wait
/// for the device, a count. A stage that copied its weights off the device itself, or
/// by a function of its own, would be seen by none of the checks in the stores. Every
/// call the park of a stage makes is therefore of a listed kind, in the crates that
/// build stages over the stores, and anything else is reported to be judged. A
/// diagnostic: it reads names, and a listed name that came to mean something else would
/// pass. What a park takes beside an open call is seen by calling it.
#[test]
fn a_stage_takes_its_weights_off_a_device_only_by_parking_its_stores() {
    let root = workspace();
    let mut wrong = Vec::new();
    let mut read = BTreeSet::new();
    let mut made = BTreeSet::new();
    for krate in STAGES_OVER_THE_STORES {
        for file in production_files(&root, krate) {
            let parks = parks_of_stages(&file.text);
            if parks.is_empty() {
                continue;
            }
            made.extend(
                parks
                    .iter()
                    .flat_map(|(_, calls)| calls.iter().map(|call| call.to_string())),
            );
            wrong.extend(park_calls_of_no_listed_kind(
                &file.path,
                &file.text,
                WHAT_A_STAGES_PARK_CALLS,
            ));
            read.insert(file.path);
        }
    }
    for (file, whose) in STAGES_WHOSE_PARK_IS_READ {
        if !read.contains(*file) {
            wrong.push(format!("the rule read no park in {file}, of {whose}"));
        }
    }
    // A name no park calls any more would stay a permission nobody judged.
    for (kind, names) in WHAT_A_STAGES_PARK_CALLS {
        for name in *names {
            if !made.contains(*name) {
                wrong.push(format!(
                    "`{name}` is listed for the park of a stage ({kind}) and no park calls it"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} found:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

const PARKS_THAT_MOVE_WEIGHTS: &str = r#"
    impl ParkableStage for ThroughItsStores {
        fn park_to_host(&mut self) -> Result<usize> {
            self.backend.sync_compute()?;
            let mut freed = self.scratch.release()?;
            if let Some(window) = self.window.take() {
                freed += window.mapped_bytes();
            }
            for (_, part) in self.parts.iter_mut() {
                freed += part.park_to_host()?;
            }
            freed += self.weights.park_to_pinned_host()?;
            self.parked = true;
            Ok(freed)
        }
    }
    impl AtRest for ThroughItsStores {
        fn park(&mut self) -> Result<usize> {
            self.park_to_host()
        }
    }
    impl ParkableStage for CopiesItself {
        fn park_to_host(&mut self) -> Result<usize> {
            let mut host = vec![0u8; self.weights.len_bytes()];
            self.weights.copy_to_host(&mut host)?;
            self.host = Some(host);
            Ok(self.weights.unmap())
        }
    }
    impl ParkableStage for ByAFunctionOfItsOwn {
        fn park_to_host(&mut self) -> Result<usize> {
            let freed = self.scratch.release()?;
            Ok(freed + self.keep_on_the_host()?)
        }
    }
    impl AtRest for KeptByItsHandle {
        fn park(&mut self) -> Result<usize> {
            save_weights(&self.backend, &mut self.blocks)
        }
    }
    impl ByAFunctionOfItsOwn {
        fn keep_on_the_host(&mut self) -> Result<usize> {
            self.weights.copy_to_host(&mut self.host)?;
            Ok(self.weights.unmap())
        }
    }
"#;

#[test]
fn a_park_that_moves_weights_by_a_way_of_its_own_is_reported() {
    let file = "crates/dinkster-models/src/new_stage.rs";
    let text = production_text(PARKS_THAT_MOVE_WEIGHTS);
    let nothing = "which is listed as nothing the park of a stage does";
    assert_eq!(
        park_calls_of_no_listed_kind(file, &text, WHAT_A_STAGES_PARK_CALLS),
        [
            format!("`park_to_host` in {file} calls `copy_to_host`, {nothing}"),
            format!("`park_to_host` in {file} calls `len_bytes`, {nothing}"),
            format!("`park_to_host` in {file} calls `keep_on_the_host`, {nothing}"),
            format!("`park` in {file} calls `save_weights`, {nothing}"),
        ]
    );
    // A function that is no park is not read by this rule, whatever it copies.
    let parks: Vec<&str> = parks_of_stages(&text)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        parks,
        [
            "park_to_host",
            "park",
            "park_to_host",
            "park_to_host",
            "park"
        ]
    );
}

/// The census sorts an export by what its body spells. A spelling the runtime no longer
/// uses sorts nothing, and a list that keeps it reads as if it still did, so each one
/// is found in the production text of the ports.
#[test]
fn every_spelling_the_census_sorts_exports_by_is_in_the_source() {
    let root = workspace();
    let compact: String = PORT_CRATES
        .iter()
        .flat_map(|krate| production_files(&root, krate))
        .flat_map(|file| file.text.chars().collect::<Vec<_>>())
        .filter(|c| !c.is_whitespace())
        .collect();
    let unused: Vec<&str> = GRANT_CHECKS
        .iter()
        .chain(OPEN_CALL_CHECKS)
        .copied()
        .filter(|check| !compact.contains(check))
        .collect();
    assert!(
        unused.is_empty(),
        "spelled nowhere in {PORT_CRATES:?}: {unused:?}"
    );
}

/// Where the exports keep the model of a handle: the crate, the file and the type, and
/// the field of a handle that holds it.
const KEEPER_OF_HANDLE_MODELS: (&str, &str, &str) = (
    "crates/dinkster-ffi",
    "crates/dinkster-ffi/src/managed.rs",
    "Execution",
);
const WHERE_A_HANDLE_KEEPS_ITS_MODEL: &str = "execution";

/// The methods of the keeper that hand out a model at rest, which nothing runs.
const HANDS_OUT_AT_REST: &[&str] = &["at_rest", "at_rest_mut", "resting"];

/// What a model at rest offers its holder, by the type that offers it: the trait of a
/// stage and the view of a diffusion engine. Each says what a model is or holds, or
/// gives device memory back. A method added to either is read here before it is
/// reachable under no grant.
const OFFERED_AT_REST: &[(&str, &str, &[&str])] = &[
    (
        "crates/dinkster-models/src/managed.rs",
        "AtRest",
        &[
            "mapped_bytes",
            "host_weight_owners",
            "part_weight_owners",
            "is_parked",
            "park",
        ],
    ),
    (
        "crates/dinkster-models/src/managed.rs",
        "Resting",
        &[
            "of",
            "family_kind",
            "world_size",
            "host_weight_owners",
            "factor_owner",
            "mapped_bytes_by_rank",
            "park_rank",
        ],
    ),
];

/// Whether a method of the keeper named `name` starts a call or hands out a model at
/// rest: the two ways to a handle's model.
fn is_a_way_to_a_handles_model(name: &str) -> bool {
    name == "run" || name.starts_with("run_") || HANDS_OUT_AT_REST.contains(&name)
}

/// Where `text`, the production text of `file`, reaches into the field that keeps a
/// handle's model by anything but a call the keeper starts or the model at rest.
fn reaches_a_handles_model_otherwise(file: &str, text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut wrong = Vec::new();
    for at in occurrences(text, WHERE_A_HANDLE_KEEPS_ITS_MODEL) {
        let dot = skip_space(bytes, at + WHERE_A_HANDLE_KEEPS_ITS_MODEL.len());
        if bytes.get(dot) != Some(&b'.') {
            continue;
        }
        let name = ident_at(text, skip_space(bytes, dot + 1));
        if !is_a_way_to_a_handles_model(name) {
            wrong.push(format!(
                "{file}:{} reaches a handle's model by `{WHERE_A_HANDLE_KEEPS_ITS_MODEL}.{name}`",
                line_of(text, at)
            ));
        }
    }
    wrong
}

/// What `text`, the production text of the keeper's file, offers of a kept model past
/// those two ways: a public field, a conversion to a reference, or a method other
/// files can call that is neither way and does not make a keeper.
fn keeper_offers_a_model_otherwise(text: &str, keeper: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut wrong = Vec::new();
    for at in occurrences(text, keeper) {
        if !text[..at].trim_end().ends_with("struct") {
            continue;
        }
        let end = item_end(bytes, at);
        if occurrences(&text[at..end], "pub").next().is_some() {
            wrong.push(format!("a field of `{keeper}` is public"));
        }
    }
    for block in impl_blocks(text) {
        if block.type_name != keeper {
            continue;
        }
        if let Some(lends) = &block.trait_name {
            let lends_the_model = ["Deref", "DerefMut", "AsRef", "AsMut", "Borrow", "BorrowMut"];
            if lends_the_model.contains(&lends.as_str()) {
                wrong.push(format!("`{keeper}` implements `{lends}`"));
            }
            continue;
        }
        for (name, at, signature) in &block.functions {
            let before = &text[..*at];
            let item = before
                .rfind([';', '}', '{'])
                .map_or(before, |from| &before[from..]);
            let visible = occurrences(item, "pub").next().is_some();
            let makes_a_keeper = signature
                .rsplit_once("->")
                .is_some_and(|(_, returned)| occurrences(returned, "Self").next().is_some());
            if visible && !is_a_way_to_a_handles_model(name) && !makes_a_keeper {
                wrong.push(format!(
                    "`{keeper}::{name}` can be called from other files and neither starts a \
                     call nor hands out a model at rest"
                ));
            }
        }
    }
    wrong
}

/// The fields of the struct whose name starts at `at`: the name and type of each.
fn fields_of(text: &str, at: usize) -> Vec<(&str, &str)> {
    let bytes = text.as_bytes();
    let Some((open, close)) = body_of(bytes, at) else {
        return Vec::new();
    };
    let mut fields = Vec::new();
    let (mut from, mut j) = (open + 1, open + 1);
    while j < close {
        match bytes[j] {
            b'(' | b'[' | b'{' => j = matching(bytes, j),
            b'<' => {
                // Generic arguments hold commas of their own.
                let mut depth = 0;
                while j < close {
                    match bytes[j] {
                        b'<' => depth += 1,
                        b'>' => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            b',' | b'}' => {
                if let Some((name, ty)) = text[from..j].split_once(':') {
                    let name = name.split_whitespace().last().unwrap_or("");
                    fields.push((name, ty.trim()));
                }
                j += 1;
                from = j;
            }
            _ => j += 1,
        }
    }
    fields
}

/// The type names in `ty`, wrappers of the standard library left out.
fn type_names(ty: &str) -> BTreeSet<&str> {
    let wrappers = [
        "Option", "Box", "Arc", "Rc", "Vec", "Mutex", "RwLock", "RefCell",
    ];
    ty.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|name| name.starts_with(|c: char| c.is_ascii_uppercase()))
        .filter(|name| !wrappers.contains(name))
        .collect()
}

/// Which handles in `text` keep a model outside the keeper. A handle is a struct with
/// the field that holds its model. The keeper in that field has to name the model it
/// keeps, and no other field of the handle may be of a kept type: a type a keeper in
/// `text` names, or the type of a field of such a type where `text` defines it.
fn handles_keeping_a_model_elsewhere(file: &str, text: &str, keeper: &str) -> Vec<String> {
    let structs: Vec<(&str, Vec<(&str, &str)>)> = occurrences(text, "struct")
        .map(|at| skip_space(text.as_bytes(), at + 6))
        .map(|at| (ident_at(text, at), fields_of(text, at)))
        .collect();
    let handles = || {
        structs.iter().filter(|(_, fields)| {
            fields
                .iter()
                .any(|(field, _)| *field == WHERE_A_HANDLE_KEEPS_ITS_MODEL)
        })
    };
    let mut kept = BTreeSet::new();
    let mut wrong = Vec::new();
    for (handle, fields) in handles() {
        for (_, ty) in fields
            .iter()
            .filter(|(field, _)| *field == WHERE_A_HANDLE_KEEPS_ITS_MODEL)
        {
            let mut named = type_names(ty);
            if !named.remove(keeper) {
                continue;
            }
            if named.is_empty() {
                wrong.push(format!(
                    "{handle} in {file} has a `{keeper}` that names no model it keeps: `{ty}`"
                ));
            }
            for name in named {
                kept.insert(name);
                // A type this file bundles models in keeps what its fields are.
                for (_, inner) in structs.iter().filter(|(other, _)| *other == name) {
                    kept.extend(inner.iter().flat_map(|(_, ty)| type_names(ty)));
                }
            }
        }
    }
    for (handle, fields) in handles() {
        for (field, ty) in fields {
            if *field == WHERE_A_HANDLE_KEEPS_ITS_MODEL {
                continue;
            }
            if let Some(model) = type_names(ty).into_iter().find(|name| kept.contains(name)) {
                wrong.push(format!(
                    "{handle} in {file} holds a `{model}` in its field `{field}`, outside its \
                     `{keeper}`"
                ));
            }
        }
    }
    wrong
}

/// What `text` lets a holder do with a model at rest through the type `offers`: the
/// methods of the trait of that name, or the public methods of the type of that name.
fn offered_at_rest(text: &str, offers: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut offered = BTreeSet::new();
    for at in occurrences(text, offers) {
        if !text[..at].trim_end().ends_with("trait") {
            continue;
        }
        if let Some((open, close)) = body_of(bytes, at) {
            for at in occurrences(&text[open..close], "fn") {
                let name = ident_at(text, skip_space(bytes, open + at + 2));
                offered.insert(name.to_string());
            }
        }
    }
    for block in impl_blocks(text) {
        if block.type_name != offers || block.trait_name.is_some() {
            continue;
        }
        for (name, at, _) in &block.functions {
            let before = &text[..*at];
            let item = before
                .rfind([';', '}', '{'])
                .map_or(before, |from| &before[from..]);
            if occurrences(item, "pub").next().is_some() {
                offered.insert(name.clone());
            }
        }
    }
    offered
}

/// The model of a handle is kept inside the handle's `Execution`, in one file, and is
/// reached from the exports in two ways only: lent to a call the keeper started, which
/// a managed handle starts under a grant its thread bound, or at rest, where it says
/// what it holds and gives device memory back and nothing runs it. So an export on a
/// managed handle that does neither has no model to run. The compiler holds the exports
/// to what the keeper offers; this diagnostic reads that the keeper still offers no
/// more, that no handle holds a model beside its keeper, and that a model at rest
/// offers only what is listed. Whether a call is refused is seen by calling it, in
/// `managed_acceptance.rs`.
#[test]
fn a_handles_model_is_reached_only_by_a_call_its_keeper_started_or_at_rest() {
    let root = workspace();
    let (krate, keeper_file, keeper) = KEEPER_OF_HANDLE_MODELS;
    let mut wrong = Vec::new();
    let (mut uses, mut read_the_keeper) = (0, false);
    for file in production_files(&root, krate) {
        if file.path == keeper_file {
            read_the_keeper = true;
            wrong.extend(keeper_offers_a_model_otherwise(&file.text, keeper));
        } else {
            uses += occurrences(&file.text, WHERE_A_HANDLE_KEEPS_ITS_MODEL).count();
            wrong.extend(reaches_a_handles_model_otherwise(&file.path, &file.text));
        }
        wrong.extend(handles_keeping_a_model_elsewhere(
            &file.path, &file.text, keeper,
        ));
    }
    assert!(
        read_the_keeper,
        "{keeper_file} is no production file of {krate}"
    );
    assert!(
        uses > 0,
        "no export uses `{WHERE_A_HANDLE_KEEPS_ITS_MODEL}`"
    );

    for (file, offers, listed) in OFFERED_AT_REST {
        let path = root.join(file);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{} cannot be read: {error}", path.display()));
        let offered = offered_at_rest(&production_text(&source), offers);
        for name in &offered {
            if !listed.contains(&name.as_str()) {
                wrong.push(format!(
                    "`{offers}::{name}` in {file} is offered of a model at rest and is not listed"
                ));
            }
        }
        for name in *listed {
            if !offered.contains(*name) {
                wrong.push(format!(
                    "`{offers}::{name}` is listed as offered of a model at rest and {file} has none"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} found:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

const A_KEEPER_AND_HANDLES_WITH_WAYS_AROUND: &str = r#"
    pub struct Keeper<T>(Kept<T>, pub Option<Bound>);
    impl<T> Keeper<T> {
        pub(crate) fn ungranted(model: T) -> Self { Self(Kept::Ungranted(model), None) }
        pub(crate) fn run(&mut self) -> Result<Lent<&mut T>> { self.begin() }
        pub(crate) fn run_shared(&self) -> Result<Lent<&T>> { self.begin_shared() }
        pub(crate) fn at_rest(&self) -> &dyn AtRest { self.held() }
        pub(crate) fn peek(&self) -> &T { self.held() }
        pub fn runner(&mut self) -> &mut T { self.held_mut() }
        fn begin(&mut self) -> Result<Lent<&mut T>> { start(self) }
    }
    impl<T> std::ops::Deref for Keeper<T> {
        type Target = T;
        fn deref(&self) -> &T { self.held() }
    }
    impl<T> Drop for Keeper<T> {
        fn drop(&mut self) {}
    }
    pub trait AtRest {
        fn mapped_bytes(&self) -> usize;
        fn park(&mut self) -> Result<usize>;
        fn forward(&mut self, x: &[f32]) -> Result<Vec<f32>> { self.park().map(|_| x.to_vec()) }
    }
    pub struct Resting<'a>(&'a mut Engine);
    impl<'a> Resting<'a> {
        pub fn of(engine: &'a mut Engine) -> Self { Self(engine) }
        pub fn world_size(&self) -> usize { self.0.world_size() }
        pub fn engine(&mut self) -> &mut Engine { self.0 }
        fn inner(&self) -> &Engine { self.0 }
    }
    struct Pair { first: Decoder, second: Option<Encoder> }
    pub struct DkKeptHandle {
        backend: Arc<Backend>,
        shape: Shape,
        pub(crate) execution: managed::Keeper<Decoder>,
    }
    pub struct DkPairHandle { pub(crate) execution: Keeper<Pair>, tokens: Tokenizer }
    pub struct DkBesideHandle { pub engine: Decoder, pub(crate) execution: managed::Keeper }
    pub struct DkSpareHandle {
        pub(crate) execution: Keeper<Pair>,
        spare: Option<Box<Encoder>>,
    }
    pub struct DkLegacyHandle { pub engine: Decoder }
    pub unsafe extern "C" fn dk_kept_decode(h: &mut DkKeptHandle) -> i32 {
        status(h.execution.run().map(|(_call, model)| model.decode()))
    }
    pub unsafe extern "C" fn dk_kept_bytes(h: &DkKeptHandle) -> usize {
        h
            .execution
            .at_rest()
            .mapped_bytes()
    }
    pub unsafe extern "C" fn dk_kept_peek(h: &DkKeptHandle) -> usize {
        h.execution.peek().len() + h.execution.0.len()
    }
    pub unsafe extern "C" fn dk_kept_runner(h: &mut DkKeptHandle) -> i32 {
        status(h
            .execution
            .runner()
            .decode())
    }
"#;

#[test]
fn a_way_to_a_handles_model_around_its_keeper_is_reported() {
    let file = "crates/dinkster-ffi/src/new_stage.rs";
    let text = production_text(A_KEEPER_AND_HANDLES_WITH_WAYS_AROUND);
    assert_eq!(
        keeper_offers_a_model_otherwise(&text, "Keeper"),
        [
            "a field of `Keeper` is public",
            "`Keeper::peek` can be called from other files and neither starts a call nor hands \
             out a model at rest",
            "`Keeper::runner` can be called from other files and neither starts a call nor \
             hands out a model at rest",
            "`Keeper` implements `Deref`",
        ]
    );
    let line = |of: &str| line_of(&text, text.find(of).unwrap());
    assert_eq!(
        reaches_a_handles_model_otherwise(file, &text),
        [
            format!(
                "{file}:{} reaches a handle's model by `execution.peek`",
                line("h.execution.peek()")
            ),
            format!(
                "{file}:{} reaches a handle's model by `execution.0`",
                line("h.execution.peek()")
            ),
            format!(
                "{file}:{} reaches a handle's model by `execution.runner`",
                line(".runner()") - 1
            ),
        ]
    );
    assert_eq!(
        handles_keeping_a_model_elsewhere(file, &text, "Keeper"),
        [
            format!("DkBesideHandle in {file} has a `Keeper` that names no model it keeps: `managed::Keeper`"),
            format!("DkBesideHandle in {file} holds a `Decoder` in its field `engine`, outside its `Keeper`"),
            format!("DkSpareHandle in {file} holds a `Encoder` in its field `spare`, outside its `Keeper`"),
        ]
    );
    let names = |names: &[&str]| -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    };
    assert_eq!(
        offered_at_rest(&text, "AtRest"),
        names(&["mapped_bytes", "park", "forward"])
    );
    assert_eq!(
        offered_at_rest(&text, "Resting"),
        names(&["of", "world_size", "engine"])
    );
}

/// Where the runtime keeps a model it loaded for a managed call, by file and type.
const KEEPER_OF_MANAGED_MODELS: (&str, &str) = ("crates/dinkster-models/src/managed.rs", "Managed");

/// What a call holds while it runs under a grant, as a method takes it.
const A_RUNNING_CALL: &str = "&Running";

/// How `text` hands out the model kept in the type `keeper`: the methods that give it
/// to a running call, and the ways it reaches a holder with no call. A way is a public
/// field, a conversion to a reference, or a method of the type that returns the model
/// or a new keeper and takes no running call.
fn handed_out_by(text: &str, keeper: &str) -> (Vec<String>, Vec<String>) {
    let bytes = text.as_bytes();
    let (mut lent, mut ways) = (Vec::new(), Vec::new());
    for at in occurrences(text, keeper) {
        let Some((open, close)) = body_of(bytes, at) else {
            continue;
        };
        if text[..at].trim_end().ends_with("struct") {
            if occurrences(&text[open..close], "pub").next().is_some() {
                ways.push(format!("a field of `{keeper}` is public"));
            }
            continue;
        }
        let Some(start) = occurrences(&text[..at], "impl").last() else {
            continue;
        };
        let header = text[start + 4..at].trim();
        // Only the header of an implementation is read: no statement lies between.
        if header.contains([';', '{', '}']) {
            continue;
        }
        if occurrences(header, "for").next().is_some() {
            for lends in ["Deref", "DerefMut", "AsRef", "AsMut", "Borrow", "BorrowMut"] {
                if occurrences(header, lends).next().is_some() {
                    ways.push(format!("`{keeper}` implements `{lends}`"));
                }
            }
            continue;
        }
        let kept = text[at + keeper.len()..open]
            .trim()
            .trim_start_matches('<')
            .trim_end_matches('>')
            .trim();
        let block = &text[open..close];
        for at in occurrences(block, "fn") {
            let name = ident_at(block, skip_space(block.as_bytes(), at + 2));
            let Some(paren) = block[at..].find('(').map(|i| at + i) else {
                continue;
            };
            let end = matching(block.as_bytes(), paren);
            let Some((body, _)) = body_of(block.as_bytes(), end) else {
                continue;
            };
            let returned = &block[end..body];
            let gives = occurrences(returned, "Self").next().is_some()
                || (!kept.is_empty() && occurrences(returned, kept).next().is_some());
            if !gives {
                continue;
            }
            let takes: String = block[paren..end]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if takes.contains(A_RUNNING_CALL) {
                lent.push(name.to_string());
            } else {
                ways.push(format!(
                    "`{keeper}<{kept}>::{name}` returns the model or a keeper of it and takes \
                     no `{A_RUNNING_CALL}`"
                ));
            }
        }
    }
    (lent, ways)
}

/// A model loaded for a managed call is kept in `Managed`, which lends it to a running
/// call and to nothing else, so a holder whose grant has closed has nothing to run. The
/// ports control `bad_port_on_an_expired_grant_is_refused_while_another_grant_is_live_on_its_device`
/// sees what a call is refused; a holder with no call cannot be compiled, so this
/// diagnostic reads that the type still offers no way around a call.
#[test]
fn a_kept_model_is_handed_to_a_running_call_and_to_nothing_else() {
    let (file, keeper) = KEEPER_OF_MANAGED_MODELS;
    let path = workspace().join(file);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{} cannot be read: {error}", path.display()));
    let (lent, ways) = handed_out_by(&production_text(&source), keeper);
    for method in ["load", "run"] {
        assert!(
            lent.iter().any(|name| name == method),
            "`{keeper}::{method}` was not read as lending the model to a running call: {lent:?}"
        );
    }
    assert!(ways.is_empty(), "{ways:#?}");
}

const A_KEEPER_WITH_WAYS_PAST_A_CALL: &str = r#"
    pub struct Kept<T> { pub model: T, from: Vec<LoadedFrom> }
    impl<T> Kept<T> {
        pub fn load(call: &Running, load: impl FnOnce() -> Result<T>) -> Result<Self> {
            Ok(Self { model: load()?, from: Vec::new() })
        }
        pub fn run(&mut self, call: &Running) -> Result<&mut T> { Ok(&mut self.model) }
        pub fn loaded_from(&self) -> &[LoadedFrom] { &self.from }
        pub fn peek(&self) -> &T { &self.model }
        pub fn adopt(model: T) -> Self { Self { model, from: Vec::new() } }
    }
    impl Kept<Engine> {
        pub fn resting(&mut self) -> Resting<'_> { Resting(&mut self.model) }
        pub fn engine(&mut self) -> &mut Engine { &mut self.model }
    }
    impl<T> std::ops::Deref for Kept<T> {
        type Target = T;
        fn deref(&self) -> &T { &self.model }
    }
    pub fn spawn(call: &Running) -> Result<Kept<Engine>> { Kept::load(call, build) }
"#;

#[test]
fn a_way_to_a_kept_model_past_a_running_call_is_reported() {
    let (lent, ways) = handed_out_by(&production_text(A_KEEPER_WITH_WAYS_PAST_A_CALL), "Kept");
    assert_eq!(lent, ["load", "run"]);
    assert_eq!(
        ways,
        [
            "a field of `Kept` is public",
            "`Kept<T>::peek` returns the model or a keeper of it and takes no `&Running`",
            "`Kept<T>::adopt` returns the model or a keeper of it and takes no `&Running`",
            "`Kept<Engine>::engine` returns the model or a keeper of it and takes no `&Running`",
            "`Kept` implements `Deref`",
        ]
    );
}

#[test]
fn the_census_reads_the_engines_only_loads_without_a_grant_return() {
    let census = census();
    let handles = census.ungranted_handles();
    for handle in [
        "DkUnetEngineHandle",
        "DkWanEngineHandle",
        "DkH3EngineHandle",
    ] {
        assert!(
            handles.contains(handle),
            "{handle} is not among {handles:?}"
        );
    }
    // A handle a managed load returns as well is judged by the rule for managed handles.
    assert!(
        handles.is_disjoint(&census.managed_handles()),
        "{handles:?}"
    );
    let exports = census.exports_checking(&handles, OPEN_CALL_CHECKS);
    let asks = |name: &str| {
        exports
            .iter()
            .find(|(export, ..)| export == name)
            .unwrap_or_else(|| panic!("{name} was not found on an engine loaded without a grant"))
            .4
    };
    // An export a macro defines, and one written out.
    assert!(asks("dk_wan_attach_adapter_hooks"));
    assert!(asks("dk_unet_attach_animatediff"));
    assert!(!asks("dk_unet_engine_destroy"));
}

#[test]
fn managed_code_does_not_reach_unmanaged_modules() {
    let findings = census().reached_unmanaged_code();
    assert!(findings.is_empty(), "{}", report(&findings));
}

/// A workspace on disk with the three crates the census reads.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("managed-boundary-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let tree = Self(root);
        tree.write(
            "crates/dinkster-hal/src/lib.rs",
            r#"
            pub struct CudaBackend;
            impl CudaBackend {
                pub fn vram_budget_bytes(&self) -> usize { 0 }
                pub fn device_ordinal(&self) -> usize { 0 }
            }
            pub struct VmmAllocation;
            impl VmmAllocation {
                pub fn alloc(backend: &CudaBackend, bytes: usize) -> Result<Self> { todo!() }
                pub fn bytes(&self) -> usize { 0 }
            }
            pub struct ManagedWorkspace;
            impl ManagedWorkspace {
                pub fn new(backend: &CudaBackend) -> Self { Self }
                pub fn fit(&mut self, bytes: usize) -> Result<bool> { Ok(false) }
            }
            "#,
        );
        tree.write("crates/dinkster-ffi/src/lib.rs", "");
        tree
    }

    fn write(&self, path: &str, source: &str) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, source).unwrap();
    }

    fn census(&self, unmanaged: &[&str]) -> Census {
        Census::of(&self.0, unmanaged)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const CONFORMING_PORT: &str = r#"
    use dinkster_hal::ManagedWorkspace;
    pub struct NewModel { scratch: ManagedWorkspace }
    impl DiffusionModel for NewModel {
        fn managed(&self) -> Option<&dyn ManagedResources> { Some(self) }
        fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> { Some(self) }
        fn forward(&mut self, bytes: usize) -> Result<()> {
            // VmmAllocation::alloc(&be, 64 << 20) would bypass the pool's accounting.
            let message = "backend.vram_budget_bytes() / 3 and 1280 << 20";
            // Page alignment is a fact of the layout, not a reserve.
            self.scratch.fit(bytes.next_multiple_of(2 << 20))?;
            Ok(())
        }
    }
    #[cfg(test)]
    mod tests {
        fn fixture(be: &CudaBackend) { let _ = VmmAllocation::alloc(be, 4 << 20); }
    }
    #[test]
    fn a_test_beside_the_code(be: &CudaBackend) { let _ = be.vram_budget_bytes() / 2; }
"#;

#[test]
fn a_conforming_port_in_a_new_file_passes_every_rule() {
    let tree = Tree::new("conforming");
    tree.write(
        "crates/dinkster-models/src/lib.rs",
        "pub mod new_family;\n#[cfg(test)]\nmod probes;\n",
    );
    tree.write("crates/dinkster-models/src/new_family.rs", CONFORMING_PORT);
    // Compiled only for tests: free to allocate as it likes.
    tree.write(
        "crates/dinkster-models/src/probes.rs",
        "impl DiffusionModel for Probe { fn f(&self) { VmmAllocation::alloc(be, 1 << 20); } }",
    );
    tree.write(
        "crates/dinkster-ffi/src/lib.rs",
        r#"
        #[no_mangle]
        pub unsafe extern "C" fn dk_new_family_create(
            grant: u64,
            backend: &DkBackendHandle,
            checkpoint: *const c_char,
        ) -> *mut DkNewFamilyHandle { todo!() }
        #[no_mangle]
        pub unsafe extern "C" fn dk_new_family_set_prompt(h: &mut DkNewFamilyHandle, text: *const c_char) -> i32 { 0 }
        "#,
    );
    let census = tree.census(&[]);
    let models = census.managed_models();
    assert_eq!(models.len(), 1, "the new file was not read as a port");
    assert_eq!(models[0].0, "NewModel");
    assert_eq!(census.weight_loading_exports().len(), 1);
    for findings in [
        census.undeclared_resources(),
        census.raw_allocations(),
        census.budget_arithmetic(),
        census.unadmitted_loads(),
        census.reached_unmanaged_code(),
    ] {
        assert!(findings.is_empty(), "{}", report(&findings));
    }
}

#[test]
fn a_new_file_that_bypasses_the_shared_runtime_is_reported_rule_by_rule() {
    let tree = Tree::new("bypassing");
    tree.write("crates/dinkster-models/src/lib.rs", "pub mod families;\n");
    tree.write(
        "crates/dinkster-models/src/families/mod.rs",
        "mod new_family;\n",
    );
    tree.write(
        "crates/dinkster-models/src/families/new_family.rs",
        r#"
        use dinkster_hal::VmmAllocation as Device;
        pub struct NewModel { weights: VmmAllocation }
        impl<'a> crate::unified::DiffusionModel for NewModel<'a> {
            fn forward(&mut self, be: &CudaBackend) -> Result<()> {
                let headroom = (1280 << 20).min(be.vram_budget_bytes() / 3);
                let activations = VmmAllocation::alloc(be, headroom)?;
                Ok(())
            }
        }
        "#,
    );
    tree.write(
        "crates/dinkster-ffi/src/lib.rs",
        r#"
        #[no_mangle]
        pub unsafe extern "C" fn dk_new_family_create(
            backend: &DkBackendHandle,
            ckpt_path: *const c_char,
        ) -> *mut DkNewFamilyHandle { todo!() }
        "#,
    );
    let census = tree.census(&[]);
    let file = "crates/dinkster-models/src/families/new_family.rs";
    let whats = |findings: Vec<Finding>| -> Vec<(String, usize, String)> {
        findings
            .into_iter()
            .map(|f| (f.file, f.line, f.what))
            .collect()
    };
    assert_eq!(
        whats(census.undeclared_resources()),
        [(
            file.to_string(),
            4,
            "NewModel inherits managed and managed_mut instead of stating it".to_string()
        )]
    );
    assert_eq!(
        whats(census.raw_allocations()),
        [
            (
                file.to_string(),
                2,
                "renames VmmAllocation, which hides its allocations from this census".to_string()
            ),
            (
                file.to_string(),
                7,
                "calls VmmAllocation::alloc itself".to_string()
            ),
        ]
    );
    assert_eq!(
        whats(census.budget_arithmetic()),
        [
            (
                file.to_string(),
                6,
                "fixes 1280 << 20 bytes of memory policy".to_string()
            ),
            (
                file.to_string(),
                6,
                "reads device memory with vram_budget_bytes()".to_string()
            ),
        ]
    );
    assert_eq!(
        whats(census.unadmitted_loads()),
        [(
            "crates/dinkster-ffi/src/lib.rs".to_string(),
            3,
            "dk_new_family_create opens weights without the call's admission".to_string()
        )]
    );
}

#[test]
fn an_unmanaged_module_is_exempt_only_while_managed_code_cannot_reach_it() {
    let tree = Tree::new("unmanaged");
    let legacy = "crates/dinkster-models/src/legacy_family.rs";
    tree.write(
        "crates/dinkster-models/src/lib.rs",
        "pub mod legacy_family;\npub mod registry;\n",
    );
    tree.write(
        legacy,
        "impl DiffusionModel for LegacyModel { fn f(&self, be: &CudaBackend) { VmmAllocation::alloc(be, 1 << 20); } }",
    );
    tree.write(
        "crates/dinkster-models/src/registry.rs",
        "pub fn load() {}\n",
    );

    // Not named: the port rules apply to it like to any other file.
    let census = tree.census(&[]);
    assert_eq!(census.undeclared_resources().len(), 1);
    assert_eq!(census.raw_allocations().len(), 1);

    // Named and unreachable: exempt.
    let census = tree.census(&[legacy]);
    assert!(census.undeclared_resources().is_empty());
    assert!(census.raw_allocations().is_empty());
    assert!(
        census.reached_unmanaged_code().is_empty(),
        "{}",
        report(&census.reached_unmanaged_code())
    );

    // Named but loaded by managed code: the exemption is refused.
    tree.write(
        "crates/dinkster-models/src/registry.rs",
        "use crate::legacy_family::LegacyModel;\nuse dinkster_nn::legacy_family::Unrelated;\n",
    );
    let reached = tree.census(&[legacy]).reached_unmanaged_code();
    assert_eq!(reached.len(), 1, "{}", report(&reached));
    assert_eq!(
        (reached[0].file.as_str(), reached[0].line),
        ("crates/dinkster-models/src/registry.rs", 1)
    );

    // A managed port cannot be named unmanaged.
    tree.write(legacy, "impl DiffusionModel for UnifiedFluxModel {}");
    tree.write("crates/dinkster-models/src/registry.rs", "");
    let reached = tree
        .census(&[legacy, "crates/dinkster-models/src/gone.rs"])
        .reached_unmanaged_code();
    assert_eq!(reached.len(), 2, "{}", report(&reached));
}

const EXPORTS_ON_A_MANAGED_HANDLE: &str = r#"
    pub struct DkNewFamilyHandle { engine: Engine, execution: Execution }
    #[no_mangle]
    pub unsafe extern "C" fn dk_managed_new_family_create(
        grant: u64,
        backend: &DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut DkNewFamilyHandle { todo!() }
    #[no_mangle]
    pub unsafe extern "C" fn dk_legacy_create(
        backend: &DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut DkLegacyHandle { todo!() }

    // Runs under the grant its handle is bound to.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_sample(h: &mut DkNewFamilyHandle) -> i32 {
        h.execution.run(|| h.engine.sample())
    }
    // Through a function of the crate, which spells the check over several lines.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_sample_v2(
        h: *mut DkNewFamilyHandle,
        cancelled: Option<extern "C" fn() -> bool>,
    ) -> i32 { sample(h) }
    unsafe fn sample(h: *mut DkNewFamilyHandle) -> i32 {
        (*h)
            .execution
            .run_with(|| 0)
    }
    // Through another export.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_sample_v3(h: *mut DkNewFamilyHandle) -> i32 {
        dk_new_family_sample_v2(h, None)
    }
    // Takes the number of the grant.
    #[no_mangle]
    pub unsafe extern "C" fn dk_managed_new_family_bind(grant: u64, h: &mut DkNewFamilyHandle) -> i32 { 0 }
    // Starts a call that carries no grant, which a managed handle refuses.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_encode(h: &mut DkNewFamilyHandle) -> i32 {
        let model = h.execution.run_ungranted_for("this encode carries no grant")?;
        model.encode()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_destroy(h: *mut DkNewFamilyHandle) { drop(Box::from_raw(h)) }

    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_decode(h: &mut DkNewFamilyHandle) -> i32 { h.engine.decode() }
    // Names the check in a comment and a message, and calls a method named like `sample`.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_preview(h: &mut DkNewFamilyHandle) -> i32 {
        // h.execution.run(|| ...) is still to come.
        let message = "execution.run";
        h.engine.sample()
    }
    // Through a function of the crate that holds no check.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_upscale(h: &mut DkNewFamilyHandle) -> i32 { upscale(h) }
    fn upscale(h: &mut DkNewFamilyHandle) -> i32 { h.engine.upscale() }
    // Through a name two functions share, of which one holds no check.
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_family_tile(h: &mut DkNewFamilyHandle) -> i32 { tile(h) }
    fn tile(h: &mut DkNewFamilyHandle) -> i32 { h.execution.run(|| 0) }
    mod preview { fn tile(h: &mut DkNewFamilyHandle) -> i32 { h.engine.tile() } }

    // A handle no managed load returns is judged by the rules for loads, not by this one.
    #[no_mangle]
    pub unsafe extern "C" fn dk_legacy_run(h: &mut DkLegacyHandle) -> i32 { 0 }
"#;

const EXPORTS_ON_AN_ENGINE_LOADED_WITHOUT_A_GRANT: &str = r#"
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_engine_create(
        backend: *const DkBackendHandle,
        ckpt_path: *const c_char,
    ) -> *mut DkOldEngineHandle { load(backend, ckpt_path) }
    // Asks the process before it reads anything.
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_attach_adapter_hooks(h: *mut DkOldEngineHandle, hooks_json: *const c_char) -> i32 {
        ensure_no_managed_call()?;
        (*h).engine.attach(hooks_json)
    }
    // Asks through a function of the crate.
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_encode(h: *mut DkOldEngineHandle) -> i32 { started(h) }
    unsafe fn started(h: *mut DkOldEngineHandle) -> i32 {
        if dinkster_hal::managed_call_open() { return -1; }
        (*h).engine.encode()
    }
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_forward(h: *mut DkOldEngineHandle) -> i32 { (*h).engine.forward() }
    // Reads the checkpoint again, and takes no path that would say so.
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_clear_merge(h: *mut DkOldEngineHandle) -> i32 { (*h).engine.clear_merge() }
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_engine_destroy(h: *mut DkOldEngineHandle) { drop(Box::from_raw(h)) }

    // An engine a managed load returns as well is judged by the rule for managed handles.
    #[no_mangle]
    pub unsafe extern "C" fn dk_managed_new_create(
        grant: u64,
        backend: *const DkBackendHandle,
        ckpt_path: *const c_char,
    ) -> *mut DkNewHandle { load(grant, backend, ckpt_path) }
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_create(
        backend: *const DkBackendHandle,
        ckpt_path: *const c_char,
    ) -> *mut DkNewHandle { load(0, backend, ckpt_path) }
    #[no_mangle]
    pub unsafe extern "C" fn dk_new_decode(h: *mut DkNewHandle) -> i32 { (*h).engine.decode() }
    // A park is reported like any other export until it is listed for what it does.
    #[no_mangle]
    pub unsafe extern "C" fn dk_old_park(h: *mut DkOldEngineHandle) -> usize { (*h).engine.park_to_host() }
"#;

#[test]
fn an_export_on_an_engine_loaded_without_a_grant_is_reported_unless_it_asks_or_is_listed() {
    let tree = Tree::new("ungranted-handles");
    tree.write("crates/dinkster-models/src/lib.rs", "");
    tree.write("crates/dinkster-ffi/src/lib.rs", "mod old_family;\n");
    let file = "crates/dinkster-ffi/src/old_family.rs";
    tree.write(file, EXPORTS_ON_AN_ENGINE_LOADED_WITHOUT_A_GRANT);
    let census = tree.census(&[]);
    let handles = census.ungranted_handles();
    assert_eq!(handles.iter().collect::<Vec<_>>(), ["DkOldEngineHandle"]);
    let whats = |no_check: &[(&str, &[&str])]| -> Vec<(usize, String)> {
        census
            .exports_that_do_not_ask(no_check)
            .into_iter()
            .map(|f| (f.line, f.what))
            .collect()
    };
    let unasked = |name: &str, line: usize| {
        (
            line,
            format!(
                "{name} takes a DkOldEngineHandle, does not ask whether a managed call is \
                 open and is not listed as needing no check"
            ),
        )
    };
    assert_eq!(
        whats(&[("frees the engine", &["dk_old_engine_destroy"])]),
        [
            unasked("dk_old_forward", 21),
            unasked("dk_old_clear_merge", 24),
            unasked("dk_old_park", 44),
        ]
    );
    // Nothing is exempt by its name, and a list cannot name what asks or what is gone.
    assert_eq!(
        whats(&[("reads a size", &["dk_old_encode", "dk_old_gone"])]),
        [
            (
                0,
                "dk_old_gone is listed as needing no check and is no export on an engine \
                 loaded without a grant"
                    .to_string()
            ),
            (
                15,
                "dk_old_encode is listed as needing no check and asks whether a managed call \
                 is open"
                    .to_string()
            ),
            unasked("dk_old_forward", 21),
            unasked("dk_old_clear_merge", 24),
            unasked("dk_old_engine_destroy", 26),
            unasked("dk_old_park", 44),
        ]
    );
}

#[test]
fn an_export_on_a_managed_handle_is_reported_unless_it_answers_to_a_grant_or_is_listed() {
    let tree = Tree::new("handles");
    tree.write("crates/dinkster-models/src/lib.rs", "");
    tree.write("crates/dinkster-ffi/src/lib.rs", "mod new_family;\n");
    let file = "crates/dinkster-ffi/src/new_family.rs";
    tree.write(file, EXPORTS_ON_A_MANAGED_HANDLE);
    let census = tree.census(&[]);
    let handles = census.managed_handles();
    assert_eq!(handles.iter().collect::<Vec<_>>(), ["DkNewFamilyHandle"]);
    let exports = census.exports_on(&handles);
    let of_kind = |answers: bool| -> Vec<&str> {
        exports
            .iter()
            .filter(|(.., answer)| *answer == answers)
            .map(|(name, ..)| name.as_str())
            .collect()
    };
    assert_eq!(
        of_kind(true),
        [
            "dk_managed_new_family_bind",
            "dk_new_family_encode",
            "dk_new_family_sample",
            "dk_new_family_sample_v2",
            "dk_new_family_sample_v3",
        ]
    );
    assert_eq!(
        of_kind(false),
        [
            "dk_new_family_decode",
            "dk_new_family_destroy",
            "dk_new_family_preview",
            "dk_new_family_tile",
            "dk_new_family_upscale",
        ]
    );
    let whats = |no_grant: &[(&str, &[&str])]| -> Vec<(String, usize, String)> {
        census
            .ungoverned_exports(&handles, no_grant)
            .into_iter()
            .map(|f| (f.file, f.line, f.what))
            .collect()
    };
    let unanswered = |name: &str, line: usize| {
        (
            file.to_string(),
            line,
            format!(
                "{name} takes a DkNewFamilyHandle, answers to no grant and is not listed as \
                     needing none"
            ),
        )
    };
    assert_eq!(
        whats(&[("frees the handle", &["dk_new_family_destroy"])]),
        [
            unanswered("dk_new_family_decode", 49),
            unanswered("dk_new_family_preview", 52),
            unanswered("dk_new_family_upscale", 59),
            unanswered("dk_new_family_tile", 63),
        ]
    );
    // Nothing is exempt by its name: an export that frees the handle is reported until
    // it is listed, and a list cannot name what is gone or what runs under a grant.
    assert_eq!(
        whats(&[(
            "reads a size",
            &[
                "dk_new_family_decode",
                "dk_new_family_gone",
                "dk_new_family_sample"
            ]
        )]),
        [
            (
                String::new(),
                0,
                "dk_new_family_gone is listed as needing no grant and is no export on a \
                 managed handle"
                    .to_string()
            ),
            (
                file.to_string(),
                17,
                "dk_new_family_sample is listed as needing no grant and answers to one".to_string()
            ),
            unanswered("dk_new_family_destroy", 46),
            unanswered("dk_new_family_preview", 52),
            unanswered("dk_new_family_upscale", 59),
            unanswered("dk_new_family_tile", 63),
        ]
    );
}
