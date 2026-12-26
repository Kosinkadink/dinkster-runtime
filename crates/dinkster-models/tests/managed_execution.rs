//! What a managed grant authorizes, and what a diffusion family has to declare to run
//! under one.

use anyhow::Result;
use dinkster_hal::pool::{ManagedGrantRequired, ManagedUseUnstated, PoolUse};
use dinkster_hal::{CudaBackend, DType, HostWeightOwner, VmmAllocation};
use dinkster_models::dit_control::MiniMaxH3FunControlEngine;
use dinkster_models::host_demand::{H3ControlSpec, HostDemand, WeightSpec};
use dinkster_models::managed::{
    family_declaration, verify_declaration, verify_declaration_for, verify_declarations,
    Declaration, Declared, DeclaredSample, LoadedFrom, Managed, ManagedGrant, ManagedResources,
    SampledLatent,
};
use dinkster_models::unified::{
    DiffusionConditioning, DiffusionFamilyKind, DiffusionModel, DiffusionTensorShape,
};
use dinkster_nn::adapter_hooks::AdapterHookSpec;
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::shared_host::SharedHostWeights;
use dinkster_nn::window_plan::{FamilyMediaDescriptor, WindowPlanLayer};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::Duration;

const MIB: usize = 1 << 20;

fn backend() -> Arc<CudaBackend> {
    // Room for a device's own context, so the tests also open a CUDA device.
    CudaBackend::new(2048 * MIB).unwrap()
}

/// A model's scratch memory on `backend`, as a workspace takes it.
fn scratch(backend: &Arc<CudaBackend>) -> Result<VmmAllocation> {
    VmmAllocation::alloc_for(backend, MIB, PoolUse::Workspace)
}

fn flux(path: &str) -> WeightSpec {
    WeightSpec::Flux1Diffusion { path: path.into() }
}

fn is_flux(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Flux1Diffusion { .. })
}

fn is_clip(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::ClipText { .. })
}

#[test]
fn a_load_is_authorized_only_for_a_checkpoint_the_call_declared_as_that_kind() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let grant = ManagedGrant::new(
        vec![
            flux("flux.safetensors"),
            WeightSpec::H3Diffusion {
                path: "h3.safetensors".into(),
                adapters: vec!["turbo.safetensors".into()],
                controls: vec![H3ControlSpec {
                    path: "fun.safetensors".into(),
                    latent: [5, 30, 52],
                    channels: Some(49),
                }],
                windowed: false,
            },
        ],
        1,
    );
    grant.assign_device(&device).unwrap();
    let devices = std::slice::from_ref(&device);
    let authorize = |path: &str, kind: fn(&WeightSpec) -> bool| {
        grant.authorize("weights", Path::new(path), devices, kind).map(drop)
    };

    assert!(authorize("flux.safetensors", is_flux).is_ok());
    let other_file = authorize("other.safetensors", is_flux).unwrap_err();
    assert!(other_file.to_string().contains("did not declare other.safetensors"), "{other_file}");
    // The file is declared, but as diffusion weights: a text encoder load is another kind.
    assert!(authorize("flux.safetensors", is_clip).is_err());
}

/// Writes a MiniMax H3 control patch of one block whose layers are two by two: enough
/// for the runtime to lay it out, which reads no weight.
fn write_tiny_control_patch(name: &str) -> PathBuf {
    let layers = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "after_proj"];
    let names = std::iter::once("control_proj_in".to_string())
        .chain(layers.iter().map(|layer| format!("control_blocks.0.{layer}")));
    let (mut header, mut end) = (Vec::new(), 0);
    for name in names {
        header.push(format!(
            r#""{name}.weight":{{"dtype":"F32","shape":[2,2],"data_offsets":[{end},{}]}}"#,
            end + 16
        ));
        end += 16;
    }
    let mut header = format!("{{{}}}", header.join(","));
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + end, 0);
    let path = std::env::temp_dir()
        .join(format!("dinkster-{name}-{}.safetensors", std::process::id()));
    std::fs::write(&path, file).unwrap();
    path
}

fn hint(patch: &Path, latent: [usize; 3], channels: Option<usize>) -> H3ControlSpec {
    H3ControlSpec { path: patch.into(), latent, channels }
}

/// MiniMax H3 weights as a call declares them, or as a sampling call uses them.
fn h3(adapters: &[&str], controls: Vec<H3ControlSpec>, windowed: bool) -> WeightSpec {
    WeightSpec::H3Diffusion {
        path: "h3.safetensors".into(),
        adapters: adapters.iter().map(PathBuf::from).collect(),
        controls,
        windowed,
    }
}

/// A call that declared `weights`, and what it says to a use of them.
fn declared(weights: Vec<WeightSpec>) -> impl Fn(WeightSpec) -> Result<(), String> {
    let grant = ManagedGrant::new(weights, 1);
    move |used| grant.authorize_use("weights", &used).map_err(|refusal| refusal.to_string())
}

/// A decode is held to the latent or the steps its call declared for that checkpoint,
/// whatever other decoders the call declared, and the refusal names the declaration.
#[test]
fn a_decode_is_held_to_what_its_call_declared_for_that_decoder() {
    // A live grant keeps loads without one out of the process.
    let _device = dinkster_hal::device_test_guard();
    let kl = |path: &str, latent| WeightSpec::AutoencoderKlDecoder { path: path.into(), latent };
    let video = |latent| WeightSpec::H3VideoDecoder { path: "video.safetensors".into(), latent };
    let audio = |steps| WeightSpec::H3AudioDecoder { path: "audio.safetensors".into(), steps };
    let wan = |latent| WeightSpec::WanVideoDecoder { path: "wan.safetensors".into(), latent };
    let call = declared(vec![
        kl("vae.safetensors", [1, 8, 8]),
        kl("large.safetensors", [4, 64, 64]),
        video([17, 48, 84]),
        audio(93),
        wan([5, 44, 80]),
    ]);

    assert_eq!(call(kl("vae.safetensors", [1, 8, 8])), Ok(()));
    // The larger declaration is another decoder's.
    for larger in [[1, 16, 16], [4, 8, 8], [1, 8, 9]] {
        let refused = call(kl("vae.safetensors", larger)).unwrap_err();
        assert!(
            refused.contains("declared vae.safetensors") && refused.contains("[1, 8, 8]"),
            "{refused}"
        );
    }
    let undeclared = call(kl("other.safetensors", [1, 8, 8])).unwrap_err();
    assert!(undeclared.contains("did not declare other.safetensors"), "{undeclared}");

    assert_eq!(call(video([17, 48, 84])), Ok(()));
    for larger in [[18, 48, 84], [17, 49, 84], [17, 48, 85]] {
        let refused = call(video(larger)).unwrap_err();
        assert!(refused.contains("[17, 48, 84]"), "{refused}");
    }
    assert_eq!(call(wan([5, 44, 80])), Ok(()));
    for larger in [[6, 44, 80], [5, 45, 80], [5, 44, 81]] {
        let refused = call(wan(larger)).unwrap_err();
        assert!(refused.contains("[5, 44, 80]"), "{refused}");
    }
    assert_eq!(call(audio(93)), Ok(()));
    let refused = call(audio(94)).unwrap_err();
    assert!(refused.contains("audio steps of [93] and was handed [94]"), "{refused}");
    // A checkpoint declared as one kind is not declared as another.
    assert!(call(WeightSpec::H3AudioDecoder { path: "video.safetensors".into(), steps: 1 }).is_err());
}

/// A control patch's layout counts the hint the sampler copies apart from the patch: the
/// hint's own bytes, at 24 channels or 49, are no part of what the patch keeps on the
/// host or of what a rank makes of the hint. A hint of any other channel count, of an
/// empty video or of no size a buffer holds has no layout.
#[test]
fn a_control_hint_is_counted_apart_from_the_patch_it_is_handed_to() {
    let patch = write_tiny_control_patch("hint-bytes");
    let layout = |latent, channels, windowed| {
        MiniMaxH3FunControlEngine::host_demand(&patch, latent, channels, windowed)
    };
    let video = [5, 30, 52];
    let positions = 5 * 30 * 52;
    let (narrow, modulation) = layout(video, None, false).unwrap();
    let (wide, _) = layout(video, Some(49), false).unwrap();
    assert_eq!((narrow.hints, wide.hints), (4 * 24 * positions, 4 * 49 * positions));
    assert_eq!(layout(video, Some(24), false).unwrap().0, narrow);
    // The patch is the same whichever hint it is handed, and so are a rank's patch rows:
    // one of 196 values for each 2 by 2 patch of each frame.
    assert_eq!((narrow.total, narrow.per_rank), (wide.total, wide.per_rank));
    assert_eq!(narrow.per_rank, 4 * 196 * 5 * 15 * 26);
    let (short, _) = layout([1, 30, 52], None, false).unwrap();
    assert_eq!((short.total, short.hints), (narrow.total, narrow.hints / 5));
    // Sampled in context windows, a rank's one buffer also has to hold a crop of the hint.
    let long = [40, 30, 52];
    let (whole, _) = layout(long, Some(49), false).unwrap();
    assert!(whole.hints > modulation);
    assert_eq!(layout(long, Some(49), false).unwrap().1, modulation);
    assert_eq!(layout(long, Some(49), true).unwrap(), (whole.clone(), whole.hints));

    for channels in [0, 1, 23, 25, 48, 50] {
        let refused = layout(video, Some(channels), false).unwrap_err().to_string();
        assert!(refused.contains("has 24 or 49 channels"), "{channels}: {refused}");
    }
    assert!(layout([0, 30, 52], None, false).is_err());
    // More values than any size, a hint no buffer holds whose rows are a size, and a
    // hint a buffer holds whose rows are none.
    for (huge, channels) in [
        ([usize::MAX, 2, 2], None),
        ([1 << 20, 1 << 20, 1 << 16], Some(49)),
        ([isize::MAX as usize / 96, 1, 1], None),
    ] {
        let refused = layout(huge, channels, false).unwrap_err().to_string();
        assert!(refused.contains("Invalid control hint size"), "{huge:?}: {refused}");
    }
    std::fs::remove_file(&patch).unwrap();
}

/// A sampling call is held to the control hints its call declared: each hint takes a
/// declaration of its own for the same patch, with its channels and its video's shape.
/// A hint for a smaller video may take the declaration of a larger one with the same
/// channels when its layout fits in it. A hint of 24 channels and one of 49 never take
/// each other's declaration, whichever the call declared.
#[test]
fn a_sampling_call_is_held_to_the_control_hints_its_call_declared() {
    let _device = dinkster_hal::device_test_guard();
    let patch = write_tiny_control_patch("declared-hints");
    let (short, long) = ([5, 30, 52], [9, 30, 52]);
    let narrow = || hint(&patch, short, None);
    let wide = || hint(&patch, short, Some(49));
    let call = declared(vec![
        flux("flux.safetensors"),
        h3(&["turbo.safetensors"], vec![narrow(), wide()], false),
    ]);
    let sampled = |controls| call(h3(&[], controls, false));

    assert_eq!(sampled(vec![]), Ok(()));
    // A hint the caller names 24 channels for is the one declared without a number.
    assert_eq!(sampled(vec![hint(&patch, short, Some(24))]), Ok(()));
    assert_eq!(sampled(vec![wide(), narrow()]), Ok(()));
    // A hint for a shorter video fits in the declaration with its channels.
    assert_eq!(sampled(vec![hint(&patch, [3, 30, 52], Some(49))]), Ok(()));
    assert_eq!(sampled(vec![hint(&patch, [3, 30, 52], None)]), Ok(()));
    // A second narrow hint does not take the wide one's declaration, nor a second wide
    // one the narrow one's.
    for (twice, channels) in [(&narrow as &dyn Fn() -> H3ControlSpec, 24), (&wide, 49)] {
        let refused = sampled(vec![twice(), twice()]).unwrap_err();
        assert!(
            refused.contains("none of which is left to cover this call's")
                && refused.ends_with(&format!("hint of {channels} channels for a [5, 30, 52] video")),
            "{refused}"
        );
    }
    // A call that declared the patch for one kind of hint is handed the other: by a
    // caller that names 24 channels or none where 49 were declared, and by one that
    // hands 49 where the declaration gave no number or 24, for the same video and for
    // a shorter one.
    let mismatched = |stated: Option<usize>, handed: Option<usize>, latent| {
        let call = declared(vec![h3(&[], vec![hint(&patch, short, stated)], false)]);
        assert_eq!(call(h3(&[], vec![hint(&patch, short, stated)], false)), Ok(()));
        let refused = call(h3(&[], vec![hint(&patch, latent, handed)], false)).unwrap_err();
        let (stated, handed) = (stated.unwrap_or(24), handed.unwrap_or(24));
        assert!(
            refused.contains(&format!("for a hint of {stated} channels for a [5, 30, 52] video"))
                && refused.contains(&format!("this call's hint of {handed} channels")),
            "{refused}"
        );
    };
    for latent in [short, [3, 30, 52]] {
        mismatched(Some(49), Some(24), latent);
        mismatched(Some(49), None, latent);
        mismatched(None, Some(49), latent);
        mismatched(Some(24), Some(49), latent);
    }

    // A patch declared twice covers two hints whenever each can have a declaration of
    // its own, in whatever order the declarations and the hints come: the hint that
    // fits in either leaves the larger one to the hint that needs it.
    let hints = |latents: [[usize; 3]; 2]| Vec::from(latents.map(|latent| hint(&patch, latent, None)));
    let frames = |count| [count, 30, 52];
    for (stated, handed) in [
        ([frames(12), frames(6)], [frames(5), frames(10)]),
        ([frames(12), frames(6)], [frames(10), frames(5)]),
        ([frames(6), frames(12)], [frames(5), frames(10)]),
        ([frames(6), frames(12)], [frames(10), frames(5)]),
        // Neither declaration is the larger: the second hint fits in the wider alone.
        ([[6, 8, 8], [12, 4, 4]], [[5, 4, 4], [6, 6, 6]]),
        ([[12, 4, 4], [6, 8, 8]], [[5, 4, 4], [6, 6, 6]]),
        ([[6, 8, 8], [12, 4, 4]], [[6, 6, 6], [5, 4, 4]]),
    ] {
        let twice = declared(vec![h3(&[], hints(stated), false)]);
        assert_eq!(twice(h3(&[], hints(handed), false)), Ok(()), "{stated:?} for {handed:?}");
    }
    // Two hints that both need the larger declaration do not share it.
    let twice = declared(vec![h3(&[], hints([frames(12), frames(6)]), false)]);
    for handed in [[frames(10), frames(11)], [frames(7), frames(7)], [frames(7), frames(13)]] {
        let refused = twice(h3(&[], hints(handed), false)).unwrap_err();
        assert!(refused.contains("none of which is left to cover"), "{refused}");
    }

    // Each declaration covers one hint.
    for more in [vec![wide(), wide(), narrow()], vec![narrow(), narrow(), wide()]] {
        let refused = sampled(more).unwrap_err();
        assert!(refused.contains("none of which is left to cover"), "{refused}");
    }
    let longer = sampled(vec![hint(&patch, long, None)]).unwrap_err();
    assert!(
        longer.contains("a hint of 24 channels for a [5, 30, 52] video")
            && longer.contains("hint of 24 channels for a [9, 30, 52] video"),
        "{longer}"
    );
    let other = sampled(vec![hint(Path::new("other.safetensors"), short, None)]).unwrap_err();
    assert!(other.contains("did not declare other.safetensors as a control patch"), "{other}");
    // The adapter the call declared is not a control patch, nor the patch an adapter.
    assert!(sampled(vec![hint(Path::new("turbo.safetensors"), short, None)]).is_err());
    assert_eq!(call(h3(&["turbo.safetensors"], vec![], false)), Ok(()));
    for attached in [vec!["turbo.safetensors", "turbo.safetensors"], vec![patch.to_str().unwrap()]] {
        let refused = call(h3(&attached, vec![], false)).unwrap_err();
        assert!(refused.contains("as an adapter of its weights"), "{refused}");
    }
    // Hints are declared beside one checkpoint, and cover no other.
    let elsewhere = WeightSpec::H3Diffusion {
        path: "other-h3.safetensors".into(),
        adapters: Vec::new(),
        controls: vec![narrow()],
        windowed: false,
    };
    assert!(call(elsewhere).unwrap_err().contains("did not declare other-h3.safetensors"));

    // A call sampled in context windows keeps a crop of each hint for every rank. A
    // call that declared no windows samples in none, with a hint or without, and one
    // that declared them may sample whole.
    let whole = declared(vec![h3(&[], vec![hint(&patch, long, Some(49))], false)]);
    assert_eq!(whole(h3(&[], vec![hint(&patch, long, Some(49))], false)), Ok(()));
    for controls in [vec![hint(&patch, long, Some(49))], vec![hint(&patch, [1, 30, 52], None)], vec![]] {
        let refused = whole(h3(&[], controls, true)).unwrap_err();
        assert!(
            refused.contains("declared h3.safetensors sampled whole")
                && refused.ends_with("samples in context windows"),
            "{refused}"
        );
    }
    let windowed = declared(vec![h3(&[], vec![hint(&patch, long, Some(49))], true)]);
    assert_eq!(windowed(h3(&[], vec![hint(&patch, long, Some(49))], true)), Ok(()));
    assert_eq!(windowed(h3(&[], vec![hint(&patch, long, Some(49))], false)), Ok(()));
    assert_eq!(windowed(h3(&[], vec![], true)), Ok(()));
    std::fs::remove_file(&patch).unwrap();
}

/// A call that named the sample `spec` gives, as the spec of a grant names it, and what
/// it says to a sample of some steps of a sampler from a latent.
fn sampling(spec: &str) -> impl Fn(usize, &str, SampledLatent) -> Result<(), String> {
    let sample: DeclaredSample = serde_json::from_str(spec).unwrap();
    let grant = ManagedGrant::new(Vec::new(), 1).sampling(sample);
    move |steps, sampler, latent| {
        grant.authorize_sample(steps, sampler, latent).map_err(|refusal| refusal.to_string())
    }
}

/// A sampling call draws the sample its call named: the same steps of the same kind of
/// sampler, from a latent of the same size. Fewer steps are another schedule and a
/// smaller latent another sample, so neither is within what was named. A call that left
/// out the schedule or the latent samples nothing.
#[test]
fn a_sampling_call_draws_the_sample_its_call_named_and_no_other() {
    // Each grant here is an open managed call, under which a load without a grant in
    // another test of this process would be refused.
    let _device = dinkster_hal::device_test_guard();
    let av = |video, audio_steps| SampledLatent::VideoAudio { video, audio_steps };
    let image = |height, width| SampledLatent::Image { height, width };

    // The spec is the admission's, whose other keys are not the grant's to read.
    let h3 = sampling(
        r#"{"weights": [], "ranks": 2, "extra": 5,
            "schedule": {"steps": 8, "sampler": "euler"},
            "latent": {"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11]}}"#,
    );
    assert_eq!(h3(8, "euler", av([7, 30, 52], 11)), Ok(()));
    // Another name for the same kind of sampler asks for the same rows.
    assert_eq!(h3(8, "Euler_A", av([7, 30, 52], 11)), Ok(()));
    for (steps, sampler) in [(9, "euler"), (7, "euler"), (8, "heun")] {
        let refused = h3(steps, sampler, av([7, 30, 52], 11)).unwrap_err();
        let said = format!("declared 8 steps of euler and samples {steps} steps of {sampler}");
        assert!(refused.contains(&said), "{refused}");
    }
    for latent in [
        av([9, 30, 52], 11),
        av([5, 30, 52], 11),
        av([7, 52, 30], 11),
        av([7, 30, 52], 12),
        av([7, 30, 52], 2),
        image(30, 52),
    ] {
        let refused = h3(8, "euler", latent).unwrap_err();
        assert!(refused.contains("declared a sample from Streams"), "{latent:?}: {refused}");
    }

    // An image latent is named by its tensor. The sampler replaces its values, so a
    // latent of any channel count names the same sample of its height and width.
    for channels in [4, 16] {
        let flux = sampling(&format!(
            r#"{{"schedule": {{"steps": 20, "sampler": "euler"}}, "latent": [1, {channels}, 96, 128]}}"#
        ));
        assert_eq!(flux(20, "euler", image(96, 128)), Ok(()));
        for latent in [image(128, 96), image(96, 64), image(112, 128), av([1, 96, 128], 1)] {
            assert!(flux(20, "euler", latent).is_err(), "{latent:?}");
        }
    }
    // Two images are not the one image a call samples, and neither is a latent with a
    // stream more, or one whose streams are not video and audio latents.
    let schedule = r#""schedule": {"steps": 20, "sampler": "euler"}"#;
    for (latent, sampled) in [
        ("[2, 16, 96, 128]", image(96, 128)),
        ("[16, 96, 128]", image(96, 128)),
        (r#"{"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11], "depth": [1]}"#, av([7, 30, 52], 11)),
        (r#"{"video": [1, 16, 7, 30, 52], "audio": [1, 32, 2, 11]}"#, av([7, 30, 52], 11)),
        (r#"{"video": [1, 24, 7, 30, 52]}"#, av([7, 30, 52], 11)),
    ] {
        let named = sampling(&format!(r#"{{{schedule}, "latent": {latent}}}"#));
        assert!(named(20, "euler", sampled).is_err(), "{latent}");
    }

    // What a call leaves out it does not get.
    let refused = sampling(r#"{"latent": [1, 16, 96, 128]}"#)(20, "euler", image(96, 128)).unwrap_err();
    assert!(refused.contains("declared no sampling schedule"), "{refused}");
    let refused = sampling(&format!("{{{schedule}}}"))(20, "euler", image(96, 128)).unwrap_err();
    assert!(refused.contains("declared no latent to sample from"), "{refused}");
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    assert!(grant.authorize_sample(20, "euler", image(96, 128)).is_err());
}

#[test]
fn diffusion_weights_of_a_family_the_call_did_not_declare_are_refused_from_the_header() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let devices = std::slice::from_ref(&device);
    let path = Path::new("model.safetensors");
    let declared_as_flux = ManagedGrant::new(vec![flux("model.safetensors")], 1);
    declared_as_flux.assign_device(&device).unwrap();
    assert!(declared_as_flux
        .authorize_diffusion(path, DiffusionFamilyKind::Flux1, devices)
        .is_ok());
    // Flux.2 and Chroma load through the same Rust model as Flux.1 and are not ports.
    for found in [
        DiffusionFamilyKind::Flux2,
        DiffusionFamilyKind::Chroma,
        DiffusionFamilyKind::Wan,
        DiffusionFamilyKind::Ltx2,
        DiffusionFamilyKind::ConvUNet,
        DiffusionFamilyKind::MiniMaxH3,
    ] {
        let refused = declared_as_flux.authorize_diffusion(path, found, devices).map(drop).unwrap_err();
        assert!(refused.to_string().contains("not the family the call declared"), "{refused}");
    }
    // A text encoder kind registers no diffusion family, whatever the header says.
    let declared_as_text =
        ManagedGrant::new(vec![WeightSpec::ClipText { path: "model.safetensors".into() }], 1);
    declared_as_text.assign_device(&device).unwrap();
    assert!(declared_as_text
        .authorize_diffusion(path, DiffusionFamilyKind::Flux1, devices)
        .is_err());
}

#[test]
fn a_load_is_refused_on_a_device_the_call_was_not_assigned() {
    let _device = dinkster_hal::device_test_guard();
    let (assigned, other) = (backend(), backend());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    let load_on = |device: &Arc<CudaBackend>| {
        grant
            .authorize("weights", Path::new("flux.safetensors"), std::slice::from_ref(device), is_flux)
            .map(drop)
    };
    let unassigned = load_on(&assigned).unwrap_err();
    assert!(unassigned.to_string().contains("was not assigned to this call"), "{unassigned}");

    grant.assign_device(&assigned).unwrap();
    assert!(load_on(&assigned).is_ok());
    // Assigning the same device again changes nothing, and counts as one grant on it.
    grant.assign_device(&assigned).unwrap();
    // The call was admitted for one device: a second backend is not its to take.
    let beyond = grant.assign_device(&other).unwrap_err();
    assert!(beyond.to_string().contains("admitted for 1 device"), "{beyond}");
    assert!(load_on(&other).is_err());
    assert!(!other.is_managed(), "a refused assignment took the backend");

    drop(grant);
    assert!(assigned.is_managed() && !assigned.has_live_grant());
}

#[test]
fn a_closed_grant_authorizes_nothing_and_its_device_refuses_model_memory() {
    let _device = dinkster_hal::device_test_guard();
    let (managed, ungranted) = (backend(), backend());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    grant.assign_device(&managed).unwrap();
    let kept = scratch(&managed).unwrap();

    grant.close();
    let devices = std::slice::from_ref(&managed);
    let stale = grant
        .authorize("weights", Path::new("flux.safetensors"), devices, is_flux)
        .map(drop)
        .unwrap_err();
    assert!(stale.to_string().contains("has been closed"), "{stale}");
    assert!(grant.assign_device(&managed).is_err());
    assert!(grant.authorize_use("weights", &flux("flux.safetensors")).is_err());

    let held = managed.pool().stats().held_bytes();
    let refused = scratch(&managed).map(drop).unwrap_err();
    assert!(refused.downcast_ref::<ManagedGrantRequired>().is_some(), "{refused}");
    assert_eq!(managed.pool().stats().held_bytes(), held);
    // Giving memory back needs no grant.
    drop(kept);
    assert!(managed.pool().stats().held_bytes() < held);
    // A backend no grant was ever given still serves the ungranted API.
    drop(VmmAllocation::alloc(&ungranted, MIB).unwrap());

    // The next call's grant opens the device again.
    let next = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    next.assign_device(&managed).unwrap();
    drop(scratch(&managed).unwrap());
}

#[test]
fn a_grant_that_has_closed_authorizes_nothing_while_another_is_live_on_its_device() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let devices = std::slice::from_ref(&device);
    let grant = |path| {
        let grant = Arc::new(ManagedGrant::new(vec![flux(path)], 1));
        grant.assign_device(&device).unwrap();
        grant
    };
    let (first, second) = (grant("first.safetensors"), grant("second.safetensors"));
    first.close();
    // The device still takes model memory, for the second call. That is no authority
    // for the first: it starts no call and authorizes no load.
    assert!(device.has_live_grant());
    assert!(first.run().is_err());
    assert!(first.authorize("weights", Path::new("first.safetensors"), devices, is_flux).is_err());
    assert!(first.ensure_assigned(devices).is_err());
    // Nor does the second call's grant cover what only the first declared.
    let running = second.run().unwrap();
    assert!(running.authorize("weights", Path::new("first.safetensors"), devices, is_flux).is_err());
    assert!(running.authorize("weights", Path::new("second.safetensors"), devices, is_flux).is_ok());
    drop(running);
    second.close();
    assert!(!device.has_live_grant());
}

/// A model loaded under a grant is kept where only a call reaches it. It is lent to a
/// call whose grant declared its checkpoint on its device: the call that loaded it, and
/// a later one that declared the same weights. A call whose grant declared other
/// weights is refused the model while both grants are live on the device, and a load
/// the grant refuses reads nothing. Calls that share the model each name themselves, so
/// they take turns in any order, and a call that started before its grant began to
/// close keeps the model until it returns. The model here counts the passes it ran,
/// which the test reads from outside: the holder of a managed model has no way to it.
#[test]
fn a_loaded_model_is_lent_only_to_a_call_whose_grant_declared_it() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let assigned = |path: &str| {
        let grant = Arc::new(ManagedGrant::new(vec![flux(path)], 1));
        grant.assign_device(&device).unwrap();
        grant
    };
    let (first, other) = (assigned("first.safetensors"), assigned("other.safetensors"));
    let from = || vec![LoadedFrom::new("diffusion weights", "first.safetensors", is_flux)];
    let passes = Arc::new(AtomicUsize::new(0));
    let load = |call: &Arc<ManagedGrant>, read: &mut bool| {
        Managed::load(&call.run()?, from(), vec![device.clone()], || {
            *read = true;
            Ok(Arc::clone(&passes))
        })
    };

    let mut read = false;
    let undeclared = load(&other, &mut read).map(drop).unwrap_err();
    assert!(undeclared.to_string().contains("did not declare first.safetensors"), "{undeclared}");
    assert!(!read, "a load the grant refused read its checkpoint");
    let mut model = load(&first, &mut read).unwrap();
    assert!(read);
    let pass = |model: &mut Managed<Arc<AtomicUsize>>, call: &Arc<ManagedGrant>| -> Result<()> {
        model.run(&call.run()?)?.fetch_add(1, Ordering::Relaxed);
        Ok(())
    };
    let model = &mut model;

    pass(model, &first).unwrap();
    let foreign = pass(model, &other).unwrap_err();
    assert!(foreign.to_string().contains("did not declare first.safetensors"), "{foreign}");
    // A later call declared the weights. It runs them once it was assigned their device.
    let second = Arc::new(ManagedGrant::new(vec![flux("first.safetensors")], 1));
    let unassigned = pass(model, &second).unwrap_err();
    assert!(unassigned.to_string().contains("was not assigned to this call"), "{unassigned}");
    second.assign_device(&device).unwrap();
    for turn in [&second, &first, &first, &second, &first] {
        pass(model, turn).unwrap();
    }
    assert_eq!(passes.load(Ordering::Relaxed), 6);

    // The first call ends with the other two live on the device. It starts no call, so
    // it has none to hand the model, and the model goes on running for the second.
    first.close();
    assert!(pass(model, &first).is_err());
    assert!(pass(model, &other).is_err());
    pass(model, &second).unwrap();

    // A call that started before its grant began to close is still lent the model, and
    // loads nothing more.
    let running = second.run().unwrap();
    let closing = {
        let second = Arc::clone(&second);
        std::thread::spawn(move || second.close())
    };
    while second.is_live() {
        std::thread::yield_now();
    }
    model.run(&running).unwrap().fetch_add(1, Ordering::Relaxed);
    assert!(model.share(&running).is_ok());
    assert!(Managed::load(&running, from(), vec![device.clone()], || Ok(())).is_err());
    drop(running);
    closing.join().unwrap();
    assert!(pass(model, &second).is_err());
    assert_eq!(passes.load(Ordering::Relaxed), 8);
}

#[test]
fn a_grant_closes_only_when_the_calls_running_under_it_have_returned() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let grant = Arc::new(ManagedGrant::new(vec![flux("flux.safetensors")], 1));
    grant.assign_device(&device).unwrap();
    let running = grant.run().unwrap();

    let (closed, waited) = mpsc::channel();
    let closing = {
        let grant = Arc::clone(&grant);
        std::thread::spawn(move || {
            grant.close();
            closed.send(()).unwrap();
        })
    };
    while grant.is_live() {
        std::thread::yield_now();
    }
    // From the moment it is closed the grant starts no call and authorizes no load.
    assert!(grant.run().is_err());
    assert!(grant.assign_device(&device).is_err());
    // The call that was already running keeps its device until it returns.
    assert!(waited.recv_timeout(Duration::from_millis(50)).is_err());
    assert!(device.has_live_grant());
    drop(scratch(&device).unwrap());

    drop(running);
    waited.recv_timeout(Duration::from_secs(30)).unwrap();
    closing.join().unwrap();
    assert!(!device.has_live_grant());
    assert!(scratch(&device).is_err());
}

/// A close made from inside a managed call waits for nothing: the call it is made in
/// could never return to it. The grant refuses new work from that moment and ends, with
/// its device, when the last call under it returns. A close from outside waits for that
/// end, also when the grant was closed before it asked.
#[test]
fn a_close_from_inside_a_call_waits_for_nothing_and_one_from_outside_waits_for_the_end() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let grant = Arc::new(ManagedGrant::new(vec![flux("flux.safetensors")], 1));
    grant.assign_device(&device).unwrap();
    let elsewhere = grant.run().unwrap();

    // A call closes its own grant while a call another thread started runs under it too.
    let (closed_inside, inside) = mpsc::channel();
    let (leave, may_leave) = mpsc::channel::<()>();
    let caller = {
        let (grant, device) = (Arc::clone(&grant), Arc::clone(&device));
        std::thread::spawn(move || {
            let own = grant.run().unwrap();
            grant.close();
            let found = (grant.run().is_err(), grant.has_ended(), device.has_live_grant());
            closed_inside.send(found).unwrap();
            may_leave.recv().unwrap();
            drop(own);
        })
    };
    let found = inside.recv_timeout(Duration::from_secs(20)).expect("the close waits for a call");
    assert_eq!(found, (true, false, true), "starts nothing, has not ended, keeps its device");

    // A thread that is in no call closes the grant that is already closed.
    let (closed, outside) = mpsc::channel();
    let closing = {
        let (grant, device) = (Arc::clone(&grant), Arc::clone(&device));
        std::thread::spawn(move || {
            grant.close();
            closed.send((grant.has_ended(), device.has_live_grant())).unwrap();
        })
    };
    assert!(outside.recv_timeout(Duration::from_millis(50)).is_err());
    leave.send(()).unwrap();
    caller.join().unwrap();
    // The call that closed it has returned and the other still runs.
    assert!(outside.recv_timeout(Duration::from_millis(50)).is_err());
    assert!(device.has_live_grant() && !grant.has_ended());
    drop(scratch(&device).unwrap());
    drop(elsewhere);
    assert_eq!(outside.recv_timeout(Duration::from_secs(20)), Ok((true, false)));
    closing.join().unwrap();
    assert!(scratch(&device).is_err());
}

/// Two calls on two threads that each close the other's grant from inside do not wait
/// for each other: both closes return while both calls run, and each grant ends when
/// its call returns.
#[test]
fn calls_that_close_each_others_grants_from_inside_do_not_wait_for_each_other() {
    let _device = dinkster_hal::device_test_guard();
    let grants = [(); 2].map(|_| Arc::new(ManagedGrant::new(vec![flux("flux.safetensors")], 1)));
    let both_run = Arc::new(std::sync::Barrier::new(2));
    let (closed, returned) = mpsc::channel();
    let calls: Vec<_> = [(0, 1), (1, 0)]
        .into_iter()
        .map(|(own, other)| {
            let (own, other) = (Arc::clone(&grants[own]), Arc::clone(&grants[other]));
            let (both_run, closed) = (Arc::clone(&both_run), closed.clone());
            let (leave, may_leave) = mpsc::channel::<()>();
            let call = std::thread::spawn(move || {
                let running = own.run().unwrap();
                both_run.wait();
                other.close();
                closed.send(()).unwrap();
                may_leave.recv().unwrap();
                drop(running);
            });
            (call, leave)
        })
        .collect();
    for _ in 0..2 {
        returned.recv_timeout(Duration::from_secs(20)).expect("the two closes wait for each other");
    }
    assert!(grants.iter().all(|grant| !grant.is_live() && !grant.has_ended()));
    for (call, leave) in calls {
        leave.send(()).unwrap();
        call.join().unwrap();
    }
    assert!(grants.iter().all(|grant| grant.has_ended()));
}

#[test]
fn a_backend_serves_loads_without_a_grant_or_managed_execution_and_never_both() {
    let _device = dinkster_hal::device_test_guard();
    // A backend that has loaded a model without a grant is never given to a call, so
    // that model cannot run on a call's authority.
    let ungranted = backend();
    assert!(ungranted.claim_ungranted());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    let refused = grant.assign_device(&ungranted).unwrap_err();
    assert!(refused.to_string().contains("loaded without a grant"), "{refused}");
    assert!(!ungranted.is_managed() && !ungranted.has_live_grant());
    assert!(grant.ensure_assigned(std::slice::from_ref(&ungranted)).is_err());
    drop(VmmAllocation::alloc(&ungranted, MIB).unwrap());

    // A backend a call was given refuses loads without a grant from then on, also after
    // the grant has closed.
    let managed = backend();
    grant.assign_device(&managed).unwrap();
    assert!(!managed.claim_ungranted());
    grant.close();
    assert!(!managed.claim_ungranted());
}

#[test]
fn no_load_without_a_grant_starts_anywhere_in_the_process_while_a_managed_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    // Before any call, a load without a grant claims the backend it was handed.
    let own = backend();
    assert!(own.claim_ungranted());

    // An open call covers every backend of the process: the one that already serves
    // loads without a grant, and one nothing has used yet. The call was given neither.
    let fresh = backend();
    let grant = Arc::new(ManagedGrant::new(vec![flux("flux.safetensors")], 1));
    assert!(dinkster_hal::managed_call_open());
    assert!(!own.claim_ungranted());
    assert!(!fresh.claim_ungranted());
    assert!(!fresh.is_managed(), "a refused load claimed the backend");

    // A second call keeps the process covered after the first has closed, and a call
    // that is closed while one of its own is still running covers it until that returns.
    let second = Arc::new(ManagedGrant::new(vec![flux("flux.safetensors")], 1));
    grant.close();
    assert!(!fresh.claim_ungranted());
    let running = second.run().unwrap();
    let closing = {
        let second = Arc::clone(&second);
        std::thread::spawn(move || second.close())
    };
    while second.is_live() {
        std::thread::yield_now();
    }
    assert!(!fresh.claim_ungranted());
    drop(running);
    closing.join().unwrap();

    // Between calls, code that was never ported loads as before.
    assert!(!dinkster_hal::managed_call_open());
    assert!(own.claim_ungranted());
    assert!(fresh.claim_ungranted());
}

#[test]
fn memory_that_states_no_use_is_refused_on_a_managed_device() {
    let _device = dinkster_hal::device_test_guard();
    let (managed, ungranted) = (backend(), backend());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    grant.assign_device(&managed).unwrap();
    let held = managed.pool().stats();

    // A managed call takes weights through an arena and scratch through a workspace.
    // An allocation that says neither is one no plan counted, also while a grant is live.
    let refused = VmmAllocation::alloc(&managed, 12_288).map(drop).unwrap_err();
    assert!(refused.downcast_ref::<ManagedUseUnstated>().is_some(), "{refused}");
    assert!(refused.to_string().contains("state no use"), "{refused}");
    assert_eq!(managed.pool().stats(), held);
    let stated = scratch(&managed).unwrap();
    assert!(managed.pool().stats().held_for(PoolUse::Workspace) >= MIB);
    drop(stated);

    // It stays refused after the grant has closed, and is not taken for a missing grant.
    grant.close();
    let refused = VmmAllocation::alloc(&managed, 12_288).map(drop).unwrap_err();
    assert!(refused.downcast_ref::<ManagedUseUnstated>().is_some(), "{refused}");
    // Code that was never ported keeps allocating this way on a backend of its own.
    drop(VmmAllocation::alloc(&ungranted, 12_288).unwrap());
}

/// A diffusion model that runs nothing, with whatever a port chose to declare.
struct Port {
    backend: Arc<CudaBackend>,
    family: DiffusionFamilyKind,
    declares: Option<Stated>,
    left_idle: usize,
}

struct Stated {
    host_weights: fn(&Port) -> Declared<Vec<Arc<dyn HostWeightOwner>>>,
    owner: Arc<SharedHostWeights>,
}

/// What `Port` states as a family: it holds host weights and loads no adapters.
fn port_declaration() -> Declaration {
    Declaration {
        host_weights: Declared::Present(()),
        adapter_factors: Declared::Absent("this port loads no adapters"),
        idle_workspace: Declared::Present(()),
    }
}

impl ManagedResources for Port {
    fn declaration() -> Declaration {
        port_declaration()
    }
    fn host_weights(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>> {
        (self.declares.as_ref().unwrap().host_weights)(self)
    }
    fn adapter_factors(&self) -> Declared<Option<Arc<dyn HostWeightOwner>>> {
        Declared::Absent("this port loads no adapters")
    }
    fn leave_workspace_idle(&mut self) -> Declared<()> {
        self.left_idle += 1;
        Declared::Present(())
    }
}

impl ParkableStage for Port {
    fn stage_name(&self) -> &str {
        "port"
    }
    fn is_parked(&self) -> bool {
        false
    }
    fn park_to_host(&mut self) -> Result<usize> {
        Ok(0)
    }
    fn resume_on_gpu(&mut self, _: usize) -> Result<usize> {
        Ok(0)
    }
}

impl DiffusionModel for Port {
    fn managed(&self) -> Option<&dyn ManagedResources> {
        self.declares.is_some().then_some(self as &dyn ManagedResources)
    }
    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        self.declares.is_some().then_some(self as &mut dyn ManagedResources)
    }
    fn family_kind(&self) -> DiffusionFamilyKind {
        self.family
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::flux_mmdit()
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        1
    }
    fn out_channels(&self) -> usize {
        1
    }
    fn context_dim(&self) -> usize {
        1
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        0
    }
    fn total_blocks(&self) -> usize {
        0
    }
    fn mapped_vmm_bytes(&self) -> usize {
        0
    }
    fn attach_adapter_hooks(&mut self, _: Vec<AdapterHookSpec>) -> Result<usize> {
        Ok(0)
    }
    fn clear_adapter_hooks(&mut self) {}
    fn update_hook_step_scales(&mut self, _: f32, _: f32, _: usize, _: Option<&[f32]>) -> Result<u64> {
        Ok(0)
    }
    fn set_window_plan_layers(&mut self, _: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}
    unsafe fn forward_raw_device(
        &mut self,
        _: *const c_void,
        _: DType,
        _: DiffusionTensorShape,
        _: &[f32],
        _: &DiffusionConditioning,
        _: (f32, f32),
        _: Option<(usize, usize)>,
        _: *mut c_void,
        _: DType,
    ) -> Result<()> {
        unreachable!()
    }
    fn forward_raw_host_f32(
        &mut self,
        _: &[f32],
        _: DiffusionTensorShape,
        _: &[f32],
        _: &DiffusionConditioning,
        _: (f32, f32),
        _: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        unreachable!()
    }
}

#[test]
fn a_family_states_what_it_holds_before_a_weight_is_read() {
    // The ported families state it. Every other family states nothing, and a load is
    // refused on that alone.
    for family in [
        DiffusionFamilyKind::Flux1,
        DiffusionFamilyKind::MiniMaxH3,
        DiffusionFamilyKind::QwenImage,
    ] {
        verify_declaration(family.as_str(), family_declaration(family).as_ref()).unwrap();
    }
    for family in [
        DiffusionFamilyKind::Flux2,
        DiffusionFamilyKind::Chroma,
        DiffusionFamilyKind::Wan,
        DiffusionFamilyKind::Ltx2,
        DiffusionFamilyKind::ConvUNet,
    ] {
        let refused =
            verify_declaration(family.as_str(), family_declaration(family).as_ref()).unwrap_err();
        assert!(refused.to_string().contains("has not been ported to managed execution"), "{refused}");
    }
    // Saying a resource is absent without a reason is the omission, stated.
    verify_declaration("port", Some(&port_declaration())).unwrap();
    for unexplained in [
        Declaration { host_weights: Declared::Absent(" "), ..port_declaration() },
        Declaration { adapter_factors: Declared::Absent(""), ..port_declaration() },
        Declaration { idle_workspace: Declared::Absent(""), ..port_declaration() },
    ] {
        let refused = verify_declaration("port", Some(&unexplained)).unwrap_err();
        assert!(refused.to_string().contains("without saying why"), "{refused}");
    }

    // Nor does a family state away what the layout of its checkpoint keeps: weights on
    // the host, or the factors of adapters the call attaches. An absence the layout
    // bears out stands.
    let layout = |total, factors| HostDemand { total, factors, ..Default::default() };
    let said = |declaration: &Declaration, layout: &HostDemand| {
        verify_declaration_for("port", Some(declaration), layout).map_err(|refusal| refusal.to_string())
    };
    assert_eq!(said(&port_declaration(), &layout(64, 0)), Ok(()));
    let refused = said(&port_declaration(), &layout(64, 8)).unwrap_err();
    assert!(
        refused.contains("keeps no adapter factors (this port loads no adapters)")
            && refused.contains("keeps 8 bytes"),
        "{refused}"
    );
    let hostless = Declaration {
        host_weights: Declared::Absent("this port streams every block"),
        ..port_declaration()
    };
    assert_eq!(said(&hostless, &layout(0, 0)), Ok(()));
    let refused = said(&hostless, &layout(64, 0)).unwrap_err();
    assert!(
        refused.contains("keeps no weights on the host (this port streams every block)")
            && refused.contains("keeps 64 bytes"),
        "{refused}"
    );
    // What is refused without a layout is refused with one.
    assert!(verify_declaration_for("port", None, &layout(0, 0)).is_err());
    let unexplained = Declaration { host_weights: Declared::Absent(""), ..port_declaration() };
    assert!(said(&unexplained, &layout(0, 0)).unwrap_err().contains("without saying why"));
}

#[test]
fn a_loaded_model_has_to_hold_what_its_family_stated() {
    let _device = dinkster_hal::device_test_guard();
    let port = |declares: Option<fn(&Port) -> Declared<Vec<Arc<dyn HostWeightOwner>>>>| Port {
        backend: backend(),
        family: DiffusionFamilyKind::Wan,
        declares: declares.map(|host_weights| Stated {
            host_weights,
            owner: SharedHostWeights::new(&[MIB]),
        }),
        left_idle: 0,
    };
    let stated = port_declaration();

    // An unported model inherits `None`: the engine reads no owners from it, and a
    // managed load refuses it by name. Its family did state what it holds, or the model
    // would not have been built, so the refusal is not the one of a family that states
    // nothing.
    let mut unported = port(None);
    let refused = verify_declarations(&unported, &stated).unwrap_err().to_string();
    assert!(refused.contains("wan stated what it holds and its loaded model states nothing"), "{refused}");
    assert!(!refused.contains("has not been ported"), "{refused}");
    assert!(unported.host_weight_owners().is_empty());
    DiffusionModel::leave_workspace_idle(&mut unported);
    assert_eq!(unported.left_idle, 0);

    // The family stated host weights: a model that names no owner, or says it has
    // none, does not hold them.
    let nameless = port(Some(|_| Declared::Present(Vec::new())));
    assert!(verify_declarations(&nameless, &stated).is_err());
    let hostless = port(Some(|_| Declared::Absent("every weight is generated on the device")));
    let refused = verify_declarations(&hostless, &stated).unwrap_err();
    assert!(refused.to_string().contains("does not hold the host weights it declared"), "{refused}");
    // A family that stated none is held to that too.
    let none_stated = Declaration {
        host_weights: Declared::Absent("every weight is generated on the device"),
        ..port_declaration()
    };
    verify_declarations(&hostless, &none_stated).unwrap();
    assert!(hostless.host_weight_owners().is_empty());

    let mut owning = port(Some(|port| {
        Declared::Present(vec![port.declares.as_ref().unwrap().owner.clone() as Arc<dyn HostWeightOwner>])
    }));
    verify_declarations(&owning, &stated).unwrap();
    assert!(verify_declarations(&owning, &none_stated).is_err());
    // What the port declared is what the engine hands an admission and calls between samples.
    let owners = owning.host_weight_owners();
    let declared: Arc<dyn HostWeightOwner> = owning.declares.as_ref().unwrap().owner.clone();
    assert!(owners.len() == 1 && Arc::ptr_eq(&owners[0], &declared));
    assert!(owning.factor_owner().is_none());
    DiffusionModel::leave_workspace_idle(&mut owning);
    assert_eq!(owning.left_idle, 1);
}
