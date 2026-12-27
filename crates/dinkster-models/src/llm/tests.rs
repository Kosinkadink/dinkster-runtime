use super::*;
use crate::host_demand::WeightSpec;
use crate::text_encoder_group::fixtures::{tiny_qwen, two_backends};

const PROMPT: [i32; 6] = [3, 17, 40, 8, 25, 1];

fn load(
    backends: &[Arc<CudaBackend>],
    method: EncoderMethod,
    path: &Path,
) -> Result<Qwen3LlmWorkgroup> {
    Qwen3LlmWorkgroup::load_as(backends, method, path, &LlmLoadOptions::default())
}

/// What a model generates from `PROMPT`: the twelve tokens it samples with one seed, and
/// the logits the last of them was sampled from.
fn generated(model: &mut Qwen3LlmWorkgroup) -> (Vec<i32>, Vec<f32>) {
    let sampling = LlmSamplingParams {
        max_new_tokens: 12,
        do_sample: true,
        temperature: 20.0,
        top_k: 0,
        top_p: 1.0,
        seed: 7,
        stop_tokens: Vec::new(),
        ..Default::default()
    };
    let tokens = model.generate(&PROMPT, &sampling).unwrap().generated_ids;
    (tokens, model.last_logits_f32().unwrap())
}

fn host_bytes(model: &Qwen3LlmWorkgroup) -> usize {
    model.host_weight_owners().iter().map(|owner| owner.held_host_bytes()).sum()
}

/// A pipeline generates the whole model's tokens from the whole model's logits, to the
/// bit, also after it has left its devices and come back.
#[test]
fn a_pipeline_generates_what_the_whole_model_generates() {
    let _device = dinkster_hal::device_test_guard();
    let Some(backends) = two_backends() else { return };
    let file = tiny_qwen("generation-pipeline");
    let mut whole = load(&backends[..1], EncoderMethod::Whole, &file.0).unwrap();
    let want = generated(&mut whole);
    assert_eq!((want.0.len(), want.1.len()), (12, 48));
    assert!(want.0.iter().any(|&token| token != want.0[0]), "{:?}", want.0);
    assert!(want.1.iter().all(|logit| logit.is_finite()));
    let dispatch = whole.dispatch();
    assert_eq!((dispatch.method, dispatch.handoff, dispatch.parts.len()), ("single", "none", 1));
    assert_eq!(dispatch.parts[0].layers, [0, 4]);

    let mut pipeline = load(&backends, EncoderMethod::Pipeline, &file.0).unwrap();
    assert_eq!(generated(&mut pipeline), want);
    let dispatch = pipeline.dispatch();
    assert_eq!((dispatch.method, dispatch.handoff), ("pp", "host"));
    let layers: Vec<_> = dispatch.parts.iter().map(|part| part.layers).collect();
    assert_eq!(layers, [[0, 2], [2, 4]]);
    assert!(dispatch.parts.iter().all(|part| part.rank.is_none()));
    assert_eq!(dispatch.activations, whole.dispatch().activations);
    // Both stages hold their layers, their KV cache and their workspace on a device, and
    // give all of it back when the model is parked.
    let held = pipeline.mapped_bytes_by_part();
    assert!(held.len() == 2 && held.iter().all(|&bytes| bytes > 0), "{held:?}");
    assert!(!pipeline.is_parked());
    assert_eq!(pipeline.park_to_host().unwrap(), held.iter().sum::<usize>());
    assert!(pipeline.is_parked());
    assert_eq!(pipeline.mapped_bytes_by_part(), [0, 0]);
    assert_eq!(generated(&mut pipeline), want, "after parking");
    assert!(!pipeline.is_parked());
    // The first and the last stage share the embedding, which is also the output head,
    // so the stages hold on the host what the whole model holds.
    assert_eq!(pipeline.host_weight_owners().len(), 3);
    if backends[0].computes_in_host_memory() {
        assert_eq!(host_bytes(&pipeline), host_bytes(&whole));
    }
}

/// Tensor parallel ranks generate on GPUs of their own from logits that are the whole
/// model's within the rounding of their sums, and are refused anywhere else.
#[test]
fn tensor_parallel_ranks_generate_on_gpus_of_their_own() {
    let _device = dinkster_hal::device_test_guard();
    let Some(backends) = two_backends() else { return };
    let file = tiny_qwen("generation-ranks");
    let ranks = load(&backends, EncoderMethod::TensorParallel, &file.0);
    if !crate::distinct_gpus(&backends) {
        let refused = ranks.err().unwrap().to_string();
        assert!(refused.contains("are not distinct GPUs of one kind"), "{refused}");
        assert!(refused.ends_with("or ask for pp, whose stages run in turn"), "{refused}");
        return;
    }
    let mut ranks = ranks.unwrap();
    let first = LlmSamplingParams { max_new_tokens: 1, ..Default::default() };
    let mut whole = load(&backends[..1], EncoderMethod::Whole, &file.0).unwrap();
    whole.generate(&PROMPT, &first).unwrap();
    ranks.generate(&PROMPT, &first).unwrap();
    let (want, got) = (whole.last_logits_f32().unwrap(), ranks.last_logits_f32().unwrap());
    let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
    for (&x, &y) in got.iter().zip(&want) {
        dot += x as f64 * y as f64;
        a += x as f64 * x as f64;
        b += y as f64 * y as f64;
    }
    let cosine = dot / (a.sqrt() * b.sqrt());
    assert!(got.len() == want.len() && cosine > 0.9999, "cosine {cosine}");
    let dispatch = ranks.dispatch();
    assert!(dispatch.method == "tp" && dispatch.handoff != "none");
    let parts: Vec<_> = dispatch.parts.iter().map(|part| (part.rank, part.layers)).collect();
    assert_eq!(parts, [(Some(0), [0, 4]), (Some(1), [0, 4])]);
    let held = ranks.mapped_bytes_by_part();
    assert!(held.iter().all(|&bytes| bytes > 0), "{held:?}");
    let tokens = generated(&mut ranks).0;
    assert!(ranks.park_to_host().unwrap() > 0 && ranks.is_parked());
    assert_eq!(generated(&mut ranks).0, tokens, "after parking");
}

/// A call that declares the model is counted the blocks the model loads as: its layers
/// and its embedding once for the whole model and for a pipeline, and each rank's share
/// of every layer for tensor parallel ranks, which share the embedding.
#[test]
fn a_call_is_counted_the_blocks_the_model_loads_as() {
    let _device = dinkster_hal::device_test_guard();
    let file = tiny_qwen("generation-demand");
    let declared = |tp_ranks| WeightSpec::Qwen3LlmGeneration { path: file.0.clone(), tp_ranks };
    let read_ahead = dinkster_safetensors::OpenFileReadAhead::host_capacity();
    let whole = declared(None).demand(None).unwrap();
    // Four layers and the embedding, each in a host mapping of its own. No block is
    // larger than a layer.
    let layer = whole.largest;
    let embedding = whole.streamed - 4 * layer;
    assert!(layer > 0 && (1..=layer).contains(&embedding), "{whole:?}");
    assert_eq!(whole.total, whole.streamed + read_ahead);
    // Each rank's share of every layer, and the embedding once between the ranks.
    let split = declared(Some(2)).demand(None).unwrap();
    assert_eq!(split.streamed, 2 * 4 * split.largest + embedding);
    assert_eq!(split.total, split.streamed + read_ahead);
    assert_eq!((declared(None).tp_ranks(), declared(Some(2)).tp_ranks()), (None, Some(2)));
    for (ranks, said) in [
        (1, "tp_ranks names two"),
        (3, "divisible by 3"),
        (9, "Invalid tp_ranks"),
    ] {
        let refused = format!("{:#}", declared(Some(ranks)).demand(None).err().unwrap());
        assert!(refused.contains(said), "{ranks}: {refused}");
    }
    // What is counted is what a backend that computes in host memory then holds, for the
    // whole model and for a pipeline alike.
    let Some(backends) = two_backends() else { return };
    if backends[0].computes_in_host_memory() {
        let model = load(&backends[..1], EncoderMethod::Whole, &file.0).unwrap();
        assert_eq!(host_bytes(&model), whole.streamed);
        drop(model);
        let model = load(&backends, EncoderMethod::Pipeline, &file.0).unwrap();
        assert_eq!(host_bytes(&model), whole.streamed);
    }
    let traits = Qwen3LlmWorkgroup::traits(&file.0).unwrap();
    let shape = traits.shape.unwrap();
    assert_eq!((traits.whole, shape.layers, shape.divided), (whole.streamed, 4, [4, 2, 128]));
}

/// A load that does not fit its method is refused before a weight is read, and says
/// what to give it instead.
#[test]
fn a_load_that_does_not_fit_its_method_says_what_would() {
    let _device = dinkster_hal::device_test_guard();
    let file = tiny_qwen("generation-refusals");
    let one = [CudaBackend::new_on_device(0, 1 << 30).unwrap()];
    let two = [Arc::clone(&one[0]), Arc::clone(&one[0])];
    let five: Vec<_> = (0..5).map(|_| CudaBackend::new_on_device(0, 1 << 30).unwrap()).collect();
    let held = one[0].pool().stats().held_bytes();
    let refused = |backends: &[Arc<CudaBackend>], method| {
        let said = load(backends, method, &file.0).err().unwrap().to_string();
        assert_eq!(one[0].pool().stats().held_bytes(), held, "{said}");
        said
    };
    use EncoderMethod::{Pipeline, TensorParallel, Whole};
    for (said, expected) in [
        (refused(&two, Whole), "A whole language model runs whole on one device and was given 2"),
        (refused(&one, Pipeline), "A pipeline language model runs on 2 to 8 devices and was given 1"),
        (refused(&one, TensorParallel), "runs on 2 to 8 devices and was given 1"),
        (refused(&two, Pipeline), "is given a device twice"),
        (refused(&two, TensorParallel), "is given a device twice"),
        (refused(&five, Pipeline), "needs a model of at least 5 layers; this one has 4"),
    ] {
        assert!(said.contains(expected), "{said}");
    }
}
