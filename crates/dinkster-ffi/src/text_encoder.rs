//! Text encoders on the devices a call gives them: the choice of a layout before an
//! encoder is loaded, and what a loaded encoder reports of the layout it runs.

use crate::sampling::{report_dispatch, DkDispatch};
use crate::{cstr_to_str, set_err};
use anyhow::{bail, ensure, Result};
use dinkster_hal::{BackendKind, BackendRegistry};
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::llm::Qwen3LlmWorkgroup;
use dinkster_models::text_encoder_group::{
    select_encoder, EncoderDispatch, EncoderSelection, EncoderStrategy, EncoderTraits,
};
use std::ffi::{c_char, CString};

fn auto() -> String {
    "auto".into()
}

#[derive(serde::Deserialize)]
struct EncoderSpec {
    /// The weights the encoder runs, as for `dk_host_admit`.
    weights: Vec<WeightSpec>,
    #[serde(default = "auto")]
    strategy: String,
    /// Bytes each offered device may map, in the order they are offered.
    budgets: Vec<usize>,
    /// The device ordinal of each offered device, or empty when each is its place in
    /// `budgets`. The reason names devices by them.
    #[serde(default)]
    ordinals: Vec<usize>,
}

/// What choosing the devices of the encoder that runs `weights` reads of it. A Qwen
/// language model on its own has the split paths, whether it encodes text or generates
/// it. One that runs with its vision tower, and the CLIP, T5 and UMT5 encoders, have
/// only the whole path.
fn encoder_traits(weights: &[WeightSpec]) -> Result<EncoderTraits> {
    use WeightSpec as W;
    let count = |kind: fn(&W) -> bool| weights.iter().filter(|weights| kind(weights)).count();
    let qwen = count(|w| {
        matches!(w, W::Qwen3VlText { .. } | W::Qwen25VlText { .. } | W::Qwen3LlmGeneration { .. })
    });
    let vision = count(|w| matches!(w, W::Qwen3VlVision { .. }));
    let clip = count(|w| matches!(w, W::ClipText { .. }));
    let t5 = count(|w| matches!(w, W::T5Text { .. }));
    ensure!(
        !weights.is_empty() && qwen + vision + clip + t5 == weights.len(),
        "Expected the weights of a text encoder"
    );
    let name = match (qwen, vision, clip, t5) {
        (1, 0, 0, 0) => match &weights[0] {
            W::Qwen3VlText { path, .. } => return EncoderTraits::qwen("A Qwen3-VL text encoder", path),
            W::Qwen25VlText { path, .. } => return EncoderTraits::qwen("A Qwen2.5-VL text encoder", path),
            W::Qwen3LlmGeneration { path, .. } => return Qwen3LlmWorkgroup::traits(path),
            _ => bail!("Expected the weights of a text encoder"),
        },
        (1, 1, 0, 0) => "A Qwen3-VL text encoder with its vision tower",
        (0, 0, 1, 1) => "A CLIP and T5 text encoder",
        (0, 0, 1, 0) => "A CLIP text encoder",
        (0, 0, 0, 1) => "A T5 text encoder",
        _ => bail!("Expected the weights of one text encoder"),
    };
    let mut whole = 0;
    for weights in weights {
        whole += weights.demand(None)?.streamed;
    }
    Ok(EncoderTraits { name, shape: None, whole })
}

fn encoder_devices(spec: &EncoderSpec) -> Result<(EncoderSelection, String)> {
    let ordinals = &spec.ordinals;
    ensure!(
        ordinals.is_empty() || ordinals.len() == spec.budgets.len(),
        "Expected one ordinal for each offered device"
    );
    let strategy = EncoderStrategy::parse(&spec.strategy)?;
    let traits = encoder_traits(&spec.weights)?;
    // Tensor parallel ranks add their parts together on CUDA devices.
    let sums = BackendRegistry::resolve_default_kind()? == BackendKind::Cuda;
    let ordinal = |place: usize| ordinals.get(place).copied().unwrap_or(place);
    let selection = select_encoder(strategy, &traits, &spec.budgets, sums, ordinal)?;
    let reason = selection.reason_naming(ordinal);
    Ok((selection, reason))
}

/// Chooses the layout and the devices of a text encoder before any backend is opened or
/// a weight is read. `spec` is JSON: `weights`, what the encoder runs, as for
/// `dk_host_admit`; `strategy`, what the caller asks (`auto`, `pp` or `tp`, `require:`
/// before a split that must not fall back, and `exact:N:` before either for a device
/// count that must be met, so `exact:1:auto` is the whole encoder on one device);
/// `budgets`, the bytes each offered device may map; and `ordinals`, the device ordinal
/// of each when it is not its place in `budgets`.
///
/// The places of the chosen devices in `budgets` are written to `devices`, which has
/// room for one place for each budget: the device of a whole encoder, or those of the
/// stages or ranks in order. Returns how many there are and reports to `dispatch` the
/// method to load the encoder with (`single`, `pp` or `tp`) and why the requested split
/// or some offered devices are not used. Returns `0` with the error set when a required
/// split or an exact count cannot run.
#[no_mangle]
pub unsafe extern "C" fn dk_text_encoder_devices(
    spec: *const c_char,
    devices: *mut usize,
    dispatch: Option<DkDispatch>,
) -> usize {
    let result = cstr_to_str(spec)
        .and_then(|json| Ok(serde_json::from_str::<EncoderSpec>(json)?))
        .and_then(|spec| encoder_devices(&spec))
        .and_then(|(selection, reason)| {
            ensure!(!devices.is_null(), "Missing room for the chosen devices");
            let chosen = &selection.devices;
            std::ptr::copy_nonoverlapping(chosen.as_ptr(), devices, chosen.len());
            report_dispatch(dispatch, chosen.len(), selection.method.as_str(), &reason)?;
            Ok(chosen.len())
        });
    result.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// What a loaded encoder runs as, for the read its handle offers.
pub(crate) fn dispatch_json(dispatch: &EncoderDispatch) -> Result<CString> {
    Ok(CString::new(serde_json::to_string(dispatch)?)?)
}

/// Writes as many of `parts` as `out` has `room` for and returns how many there are.
pub(crate) unsafe fn write_parts(parts: &[usize], out: *mut usize, room: usize) -> usize {
    if !out.is_null() {
        std::ptr::copy_nonoverlapping(parts.as_ptr(), out, parts.len().min(room));
    }
    parts.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_models::text_encoder_group::write_tiny_qwen;
    use std::cell::RefCell;
    use std::ffi::CStr;

    thread_local! {
        static REPORTED: RefCell<Option<(usize, String, String)>> = const { RefCell::new(None) };
    }

    extern "C" fn report(count: usize, method: *const c_char, reason: *const c_char) -> bool {
        let text = |value| unsafe { CStr::from_ptr(value) }.to_str().unwrap().to_string();
        REPORTED.set(Some((count, text(method), text(reason))));
        true
    }

    /// What `dk_text_encoder_devices` chooses for `spec`: the places it wrote, and the
    /// method and reason it reported, or the error it set.
    fn chosen(spec: &str) -> std::result::Result<(Vec<usize>, String, String), String> {
        let spec = CString::new(spec).unwrap();
        let mut devices = [usize::MAX; 4];
        REPORTED.set(None);
        let count = unsafe { dk_text_encoder_devices(spec.as_ptr(), devices.as_mut_ptr(), Some(report)) };
        if count == 0 {
            return Err(unsafe { CStr::from_ptr(crate::dk_last_error_message()) }.to_str().unwrap().to_string());
        }
        let (reported, method, reason) = REPORTED.take().expect("a choice is reported");
        assert_eq!(reported, count);
        Ok((devices[..count].to_vec(), method, reason))
    }

    /// A caller asks with the weights it would declare, a strategy and what each device
    /// may map, and is told the method to load with, the devices in order and the reason
    /// by the ordinals it gave. The encoder here has four layers of 4 MiB each.
    #[test]
    fn a_caller_is_told_the_method_and_devices_to_load_a_text_encoder_with() {
        let path = std::env::temp_dir().join(format!("tiny-qwen-devices-{}.safetensors", std::process::id()));
        write_tiny_qwen(&path).unwrap();
        let ask = |strategy: &str, budgets: &[usize]| {
            chosen(&format!(
                r#"{{"weights": [{{"kind": "qwen3_vl.text", "path": {path:?}}}], "strategy": "{strategy}",
                    "budgets": {budgets:?}, "ordinals": [4, 6, 7]}}"#
            ))
        };
        let told = |devices: &[usize], method: &str, reason: &str| {
            Ok((devices.to_vec(), method.to_string(), reason.to_string()))
        };
        let mib = 1 << 20;
        let roomy = [64 * mib; 3];
        assert_eq!(ask("auto", &roomy), told(&[0], "single", ""));
        assert_eq!(ask("pp", &roomy), told(&[0, 1, 2], "pp", ""));
        assert_eq!(ask("exact:2:require:pp", &roomy), told(&[0, 1], "pp", ""));
        assert_eq!(ask("pp", &[64 * mib, 0, 64 * mib]), told(&[0, 2], "pp", "GPU 6 was granted no memory"));
        // Sixteen MiB of layers fit no device here whole and fit two as halves.
        assert_eq!(ask("auto", &[8 * mib, 4 * mib, 8 * mib]), told(&[0, 2], "pp", ""));
        assert_eq!(ask("exact:1:auto", &[8 * mib, 4 * mib, 8 * mib]), told(&[0], "single", ""));
        let ranks = ask("tp", &roomy);
        if BackendRegistry::resolve_default_kind().unwrap() == BackendKind::Cuda {
            assert_eq!(ranks, told(&[0, 1], "tp", "the encoder's attention heads and MLP width do not divide among 3 GPUs"));
        } else {
            assert_eq!(ranks, told(&[0], "single", "tensor parallel ranks add their parts on CUDA devices"));
        }
        assert_eq!(
            ask("require:pp", &[64 * mib, 0, 0]).unwrap_err(),
            "Cannot run required text encoder strategy pp: GPU 6 was granted no memory"
        );
        assert_eq!(
            ask("exact:2:auto", &[64 * mib, 0, 0]).unwrap_err(),
            "Requested exactly 2 GPUs, but only 1 have memory available"
        );
        assert!(ask("single", &roomy).unwrap_err().contains("expected auto, pp or tp"));
        // The same file declared to generate also keeps its embedding, which is its
        // output head, on a device. It stays whole where no two devices hold half of it
        // each, is a pipeline on two that do, and is whole on a device that holds it all.
        let generates = |budgets: &[usize]| {
            chosen(&format!(
                r#"{{"weights": [{{"kind": "qwen3_llm.generation", "path": {path:?}}}], "budgets": {budgets:?}}}"#
            ))
        };
        let generation = WeightSpec::Qwen3LlmGeneration { path: path.clone(), tp_ranks: None };
        let whole = generation.demand(None).unwrap().streamed;
        let (half, small) = (whole.div_ceil(2), whole / 5);
        assert_eq!(generates(&[half - 1, small, half - 1]), told(&[0], "single", ""));
        assert_eq!(generates(&[half, small, half]), told(&[0, 2], "pp", ""));
        assert_eq!(generates(&[half, small, whole]), told(&[2], "single", ""));
        std::fs::remove_file(&path).unwrap();
    }

    /// Weights that are no text encoder, or more than one, are refused before a file is
    /// read.
    #[test]
    fn only_the_weights_of_one_text_encoder_are_given_devices() {
        let ask = |weights: &str| chosen(&format!(r#"{{"weights": {weights}, "budgets": [1]}}"#)).unwrap_err();
        let qwen = r#"{"kind": "qwen3_vl.text", "path": "absent"}"#;
        assert_eq!(ask("[]"), "Expected the weights of a text encoder");
        assert_eq!(
            ask(r#"[{"kind": "flux1.diffusion", "path": "absent"}]"#),
            "Expected the weights of a text encoder"
        );
        assert_eq!(ask(&format!("[{qwen}, {qwen}]")), "Expected the weights of one text encoder");
        assert_eq!(
            ask(&format!(r#"[{qwen}, {{"kind": "t5.text", "path": "absent"}}]"#)),
            "Expected the weights of one text encoder"
        );
    }
}
