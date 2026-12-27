//! A text encoder on the backends a call gives it: whole on one, or split across several
//! as the stages of a pipeline or the ranks of a tensor parallel workgroup.
//!
//! A caller asks for a layout in a strategy (`EncoderStrategy`), and `select_encoder`
//! turns it into a method and devices before anything is loaded, or refuses. A load is
//! then told the method, and the encoder runs that method or refuses, saying why and
//! what would let it run: an encoder loaded as a pipeline is never run whole, and one
//! loaded whole is never split.
//!
//! - Whole is the encoder as it loads on one backend. Its weights stay on the device or
//!   are streamed to it as the backend's budget allows.
//! - A pipeline gives each backend a run of consecutive layers, and the stages run in
//!   turn. Each stage keeps the layers it runs, so between them the stages hold what the
//!   whole encoder holds, and only the hidden states cross from one stage to the next.
//!   A pipeline computes the whole encoder's hidden states.
//! - Tensor parallel ranks each hold a share of every layer, run at the same time and
//!   add their parts of each projection together, on CUDA devices of their own. A rank
//!   packs its own share of the checkpoint, and the sums round differently from the
//!   whole encoder's.

use crate::qwen3_vl::{Qwen3VlEncoder, QwenEncoderArch, TextEncodeOutput};
use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::{MultiGpuCommClique, MAX_WORKGROUP_RANKS};
use dinkster_hal::{BackendKind, ComputeBackend, CudaBackend, HostWeightOwner};
use dinkster_nn::multigpu_primitives::TpShardConfig;
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::ExecutionContext;
use dinkster_safetensors::SafetensorsFile;
use serde::Serialize;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// Elements of the clique's small rings and bytes of its large buffer on each rank, as
/// the encoder's ranks and stages use them.
const CLIQUE_RING_ELEMS: usize = 16384;
const CLIQUE_LARGE_BYTES: usize = 64 << 20;

/// How an encoder is laid out on its devices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncoderMethod {
    Whole,
    Pipeline,
    TensorParallel,
}

impl EncoderMethod {
    /// The method a load is told to make: `single`, `pp` or `tp`.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "single" => Ok(Self::Whole),
            "pp" => Ok(Self::Pipeline),
            "tp" => Ok(Self::TensorParallel),
            _ => bail!("Unknown text encoder method {name:?}: expected single, pp or tp"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "single",
            Self::Pipeline => "pp",
            Self::TensorParallel => "tp",
        }
    }

    pub(crate) fn split(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Pipeline => "pipeline",
            Self::TensorParallel => "tensor parallel",
        }
    }
}

/// What a caller asks of the devices an encoder is offered, in the words a sampler's
/// strategy is asked in (`SamplingStrategy`): `auto`, `pp` or `tp`, `require:` before a
/// split that must not fall back, and `exact:N:` before either for a device count that
/// must be met. `exact:1:auto` is the encoder whole on one device.
///
/// A plain `pp` or `tp` is a preference: an encoder that cannot run it runs whole and
/// says why. `auto` keeps the encoder's weights on its devices: whole on a device that
/// holds it, and otherwise as a pipeline over the fewest devices that hold it together,
/// which computes what the whole encoder computes. It never chooses tensor parallel,
/// whose sums round differently.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EncoderStrategy {
    /// The split asked for, or `None` for `auto`.
    pub method: Option<EncoderMethod>,
    pub required: bool,
    exact: Option<usize>,
}

impl EncoderStrategy {
    pub fn parse(value: &str) -> Result<Self> {
        let (exact, value) = if let Some(rest) = value.strip_prefix("exact:") {
            let (count, method) = rest.split_once(':').context("Expected exact:count:strategy")?;
            let count = count.parse::<usize>().context("Invalid GPU count")?;
            if !(1..=MAX_WORKGROUP_RANKS).contains(&count) {
                bail!("GPU count must be between 1 and {MAX_WORKGROUP_RANKS}");
            }
            (Some(count), method)
        } else {
            (None, value)
        };
        let forced = value.strip_prefix("require:");
        let method = match forced.unwrap_or(value) {
            "auto" => None,
            "pp" => Some(EncoderMethod::Pipeline),
            "tp" => Some(EncoderMethod::TensorParallel),
            other => bail!("Unknown text encoder strategy {other:?}: expected auto, pp or tp"),
        };
        if forced.is_some() && method.is_none() {
            bail!("Choose a specific text encoder strategy to require");
        }
        Ok(Self { method, required: forced.is_some(), exact })
    }
}

/// Why an encoder does not run the split it was asked for, or runs on fewer devices
/// than it was offered. `rank` is an offered device, by its place in the offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderReason {
    OneDevice,
    NoPath { encoder: &'static str, method: EncoderMethod },
    Layers { layers: usize },
    Divides { ranks: usize },
    NotCuda,
    Budget { rank: usize },
    GroupSize,
}

impl EncoderReason {
    fn naming(self, name: impl Fn(usize) -> usize) -> Self {
        match self {
            Self::Budget { rank } => Self::Budget { rank: name(rank) },
            other => other,
        }
    }
}

impl std::fmt::Display for EncoderReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::OneDevice => write!(f, "one GPU is available to this text encoder"),
            Self::NoPath { encoder, method } => {
                write!(f, "{encoder} has no {} path in this runtime", method.split())
            }
            Self::Layers { layers } => {
                write!(f, "the encoder's {layers} layers make at most {layers} pipeline stages")
            }
            Self::Divides { ranks } => write!(
                f,
                "the encoder's attention heads and MLP width do not divide among {ranks} GPUs"
            ),
            Self::NotCuda => write!(f, "tensor parallel ranks add their parts on CUDA devices"),
            Self::Budget { rank } => write!(f, "GPU {rank} was granted no memory"),
            Self::GroupSize => write!(f, "at most {MAX_WORKGROUP_RANKS} GPUs work together"),
        }
    }
}

/// What the split paths of an encoder divide among devices.
#[derive(Clone, Copy, Debug)]
pub struct EncoderShape {
    pub layers: usize,
    /// Query heads, key heads and MLP width: tensor parallel ranks take an equal share of
    /// each.
    pub divided: [usize; 3],
}

/// What choosing an encoder's devices reads of it before it is loaded.
#[derive(Clone, Copy, Debug)]
pub struct EncoderTraits {
    /// The encoder as a refusal names it, such as `A T5 text encoder`.
    pub name: &'static str,
    /// `None` for an encoder that has only the whole path in this runtime.
    pub shape: Option<EncoderShape>,
    /// The bytes a device maps to keep the whole encoder on it.
    pub whole: usize,
}

impl EncoderTraits {
    /// A Qwen language model that encodes text, read from the header of `checkpoint`.
    pub fn qwen(name: &'static str, checkpoint: &Path) -> Result<Self> {
        let arch = QwenEncoderArch::detect(&SafetensorsFile::open(checkpoint)?)?;
        let (_, whole, _) = Qwen3VlEncoder::host_weight_capacity(checkpoint)?;
        let divided = [arch.num_q_heads, arch.num_kv_heads, arch.intermediate_size];
        Ok(Self { name, shape: Some(EncoderShape { layers: arch.num_layers, divided }), whole })
    }
}

/// The layout an encoder runs and the devices that run it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderSelection {
    pub method: EncoderMethod,
    /// The offered devices that run the encoder, by their place in the offer: the one a
    /// whole encoder is on, or those of the stages or ranks in order.
    pub devices: Vec<usize>,
    /// Why the requested split does not run.
    pub declined: Option<EncoderReason>,
    /// Why fewer devices run than were offered.
    pub limit: Option<EncoderReason>,
}

impl EncoderSelection {
    /// Empty when the requested split runs on every offered device.
    pub fn reason_naming(&self, name: impl Fn(usize) -> usize) -> String {
        let limit = self.limit.filter(|&limit| Some(limit) != self.declined);
        let parts: Vec<_> =
            self.declined.iter().chain(&limit).map(|r| r.naming(&name).to_string()).collect();
        parts.join("; ")
    }
}

/// Chooses the layout and the devices of an encoder before any of it is loaded.
///
/// `budgets` are the bytes each offered device may map, in the order they are offered,
/// and `sums` says whether the devices can add the parts of tensor parallel ranks
/// together, which CUDA devices do. A device that may map nothing takes no part.
///
/// A whole encoder goes on the first device that holds all of it, or on the one that
/// may map the most. A split takes the devices in their order, as many as it can use. A
/// part on a device that holds less than the part streams the rest, as a whole encoder
/// does, so no budget is too small to be a stage or a rank; only `auto` reads the budgets
/// to choose, and splits only when that keeps every weight on a device.
///
/// A preference that cannot run falls back to the whole encoder with the reason. A
/// required split, or an exact device count that cannot be met, fails instead, and the
/// error calls a device what `name` gives its place in the offer.
pub fn select_encoder(
    strategy: EncoderStrategy,
    traits: &EncoderTraits,
    budgets: &[usize],
    sums: bool,
    name: impl Fn(usize) -> usize,
) -> Result<EncoderSelection> {
    use EncoderReason as Reason;
    let offered = budgets.len();
    let mut usable: Vec<usize> = (0..offered).filter(|&device| budgets[device] > 0).collect();
    if usable.is_empty() {
        bail!("No offered device was granted memory for the text encoder");
    }
    let outside = match (0..offered).find(|device| !usable.contains(device)) {
        Some(rank) => Reason::Budget { rank },
        None => Reason::GroupSize,
    };
    usable.truncate(MAX_WORKGROUP_RANKS);
    if let Some(count) = strategy.exact {
        if usable.len() < count {
            bail!("Requested exactly {count} GPUs, but only {} have memory available", usable.len());
        }
        usable.truncate(count);
    }
    // The devices of a split and why they are fewer than offered, or why it cannot run.
    let split = |method: EncoderMethod| {
        let shape = traits.shape.ok_or(Reason::NoPath { encoder: traits.name, method })?;
        if usable.len() == 1 {
            return Err(if offered == 1 || strategy.exact == Some(1) { Reason::OneDevice } else { outside });
        }
        let (parts, short) = if method == EncoderMethod::Pipeline {
            (usable.len().min(shape.layers), Reason::Layers { layers: shape.layers })
        } else if !sums {
            return Err(Reason::NotCuda);
        } else {
            let divides = |ranks: &usize| shape.divided.iter().all(|size| size % ranks == 0);
            ((2..=usable.len()).rev().find(divides).unwrap_or(1), Reason::Divides { ranks: usable.len() })
        };
        if parts < 2 {
            return Err(short);
        }
        let limit = if parts < usable.len() {
            Some(short)
        } else {
            (parts < offered && strategy.exact.is_none()).then_some(outside)
        };
        Ok((usable[..parts].to_vec(), limit))
    };
    // The first device that holds the whole encoder, or the one that may map the most.
    let whole = |declined: Option<Reason>| {
        let most = usable.iter().copied().max_by_key(|&d| (budgets[d], std::cmp::Reverse(d)));
        let device = usable.iter().copied().find(|&d| budgets[d] >= traits.whole).or(most);
        EncoderSelection {
            method: EncoderMethod::Whole,
            devices: device.into_iter().collect(),
            declined,
            limit: None,
        }
    };
    let chosen = |method: EncoderMethod| match split(method) {
        Ok((devices, limit)) => EncoderSelection { method, devices, declined: None, limit },
        Err(reason) => whole(Some(reason)),
    };
    let selection = match (strategy.method, strategy.exact) {
        (Some(method), _) => chosen(method),
        // Exactly one device is the whole encoder, and exactly more is a pipeline.
        (None, Some(count)) if count > 1 => chosen(EncoderMethod::Pipeline),
        (None, Some(_)) => whole(None),
        (None, None) => {
            let resident = usable.iter().any(|&device| budgets[device] >= traits.whole);
            // The devices that may map the most, and the fewest of them whose equal
            // stages each fit.
            let mut by_room = usable.clone();
            by_room.sort_by_key(|&device| std::cmp::Reverse(budgets[device]));
            let stages = traits.shape.filter(|_| !resident).and_then(|shape| {
                (2..=by_room.len().min(shape.layers))
                    .find(|&stages| budgets[by_room[stages - 1]] >= traits.whole.div_ceil(stages))
            });
            match stages {
                Some(stages) => {
                    let mut devices = by_room[..stages].to_vec();
                    devices.sort_unstable();
                    EncoderSelection { method: EncoderMethod::Pipeline, devices, declined: None, limit: None }
                }
                None => whole(None),
            }
        }
    };
    let actual = selection.method.as_str();
    if let (true, Some(wanted)) = (strategy.required, strategy.method) {
        if selection.method != wanted {
            let reason = selection.declined.unwrap_or(Reason::OneDevice).naming(&name);
            bail!("Cannot run required text encoder strategy {}: {reason}", wanted.as_str());
        }
    }
    if let Some(count) = strategy.exact {
        if selection.devices.len() != count {
            let reason = selection.declined.or(selection.limit).unwrap_or(Reason::OneDevice);
            let reason = reason.naming(&name);
            bail!(
                "Requested exactly {count} GPUs, but {actual} uses {}: {reason}",
                selection.devices.len()
            );
        }
    }
    Ok(selection)
}

fn same_device(a: &CudaBackend, b: &CudaBackend) -> bool {
    a.kind() == b.kind() && a.device_ordinal() == b.device_ordinal()
}

pub(crate) fn ensure_one_device(encoder: &str, devices: usize) -> Result<()> {
    if devices != 1 {
        bail!(
            "{encoder} runs whole on one device and was given {devices}. Give it one device, \
             or name a method that splits it"
        );
    }
    Ok(())
}

/// Checks that `backends` are devices a split `model` can put its parts on: two to as many
/// as a workgroup has ranks, each given once.
pub(crate) fn ensure_split_devices(
    model: &str,
    method: EncoderMethod,
    backends: &[Arc<CudaBackend>],
) -> Result<()> {
    let (split, count) = (method.split(), backends.len());
    if !(2..=MAX_WORKGROUP_RANKS).contains(&count) {
        bail!(
            "A {split} {model} runs on 2 to {MAX_WORKGROUP_RANKS} devices and was given \
             {count}. Give it more than one device, or ask for the method single"
        );
    }
    let twice = |(at, backend): (usize, &Arc<CudaBackend>)| {
        backends[..at].iter().any(|other| Arc::ptr_eq(other, backend))
    };
    if backends.iter().enumerate().any(twice) {
        bail!(
            "A {split} {model} puts each of its parts on a device of its own and is given \
             a device twice. Give it each device once"
        );
    }
    Ok(())
}

/// What an encoder runs as, for whoever reports it.
#[derive(Serialize, Clone, PartialEq, Eq, Debug)]
pub struct EncoderDispatch {
    /// `single`, `pp` or `tp`.
    pub method: &'static str,
    pub parts: Vec<EncoderPart>,
    /// How the hidden states cross between the parts: `none` for a whole encoder, `peer`
    /// for devices that copy to each other directly, `device` for parts on one device, and
    /// `host` for parts that hand over through host memory.
    pub handoff: &'static str,
    /// `f32` when every part keeps its activations in FP32, else `bf16`.
    pub activations: &'static str,
}

/// One backend's part of an encoder.
#[derive(Serialize, Clone, PartialEq, Eq, Debug)]
pub struct EncoderPart {
    pub device: usize,
    pub backend: &'static str,
    /// The layers the part runs, first and one past the last.
    pub layers: [usize; 2],
    /// The part's rank in a tensor parallel workgroup.
    pub rank: Option<usize>,
}

/// The layers of each of `stages` pipeline stages of a model of `layers` layers, as
/// equal a division as there is.
pub(crate) fn stage_layers(layers: usize, stages: usize) -> Result<Vec<Range<usize>>> {
    if layers < stages {
        bail!(
            "A pipeline of {stages} stages needs a model of at least {stages} layers; \
             this one has {layers}. Give it at most {layers} devices"
        );
    }
    Ok((0..stages).map(|stage| stage * layers / stages..(stage + 1) * layers / stages).collect())
}

/// A Qwen text encoder on one backend or more, by the method its caller named.
pub struct QwenEncoderGroup {
    method: EncoderMethod,
    /// The whole encoder, or its stages or ranks in order.
    parts: Vec<Qwen3VlEncoder>,
    /// What each part of a split encoder runs a pass in. A whole encoder has its own.
    lanes: Vec<ExecutionContext>,
    /// What connects the parts of a split encoder, made for the first prompt and let go
    /// of when the encoder leaves its devices.
    clique: Option<Arc<MultiGpuCommClique>>,
}

impl QwenEncoderGroup {
    /// Loads the encoder of `checkpoint` on `backends` by `method`. A pipeline's stages
    /// take the layers in the backends' order, as equally as they divide.
    /// `full_precision_fp8` is that of `Qwen3VlEncoder::load_full_precision`.
    pub fn load(
        backends: &[Arc<CudaBackend>],
        method: EncoderMethod,
        checkpoint: &Path,
        full_precision_fp8: bool,
    ) -> Result<Self> {
        let count = backends.len();
        if method == EncoderMethod::Whole {
            ensure_one_device("A whole text encoder", count)?;
            let whole = if full_precision_fp8 {
                Qwen3VlEncoder::load_full_precision(&backends[0], checkpoint)?
            } else {
                Qwen3VlEncoder::load(&backends[0], checkpoint)?
            };
            return Ok(Self { method, parts: vec![whole], lanes: Vec::new(), clique: None });
        }
        ensure_split_devices("text encoder", method, backends)?;
        let arch = QwenEncoderArch::detect(&SafetensorsFile::open(checkpoint)?)?;
        let mut parts = Vec::with_capacity(count);
        if method == EncoderMethod::Pipeline {
            for (backend, range) in backends.iter().zip(stage_layers(arch.num_layers, count)?) {
                parts.push(Qwen3VlEncoder::load_block_range_with(
                    backend, checkpoint, range.start, range.end, full_precision_fp8,
                )?);
            }
        } else {
            if let Some(other) = backends.iter().find(|be| be.kind() != BackendKind::Cuda) {
                bail!(
                    "Tensor parallel ranks add their parts together on CUDA devices, and one \
                     of the devices given is {}. Give it CUDA devices only, or ask for pp",
                    other.kind().as_str()
                );
            }
            // Ranks wait for each other inside a pass, and a pass that streams weights
            // takes its device for itself: two ranks on one device can wait forever.
            let shares = |(at, backend): (usize, &Arc<CudaBackend>)| {
                backends[..at].iter().any(|other| same_device(other, backend))
            };
            if backends.iter().enumerate().any(shares) {
                bail!(
                    "Tensor parallel ranks run at the same time, each on a device of its \
                     own, and two of the backends given are on one device. Give it one \
                     backend for each device, or ask for pp, whose stages run in turn"
                );
            }
            arch.ensure_divides_among(count)?;
            for (rank, backend) in backends.iter().enumerate() {
                let tp = TpShardConfig::new(rank, count)?;
                parts.push(Qwen3VlEncoder::load_tp_with(backend, checkpoint, tp, full_precision_fp8)?);
            }
        }
        let lanes = backends.iter().map(ExecutionContext::new_lane).collect::<Result<_>>()?;
        Ok(Self { method, parts, lanes, clique: None })
    }

    pub fn method(&self) -> EncoderMethod {
        self.method
    }

    pub fn arch(&self) -> &QwenEncoderArch {
        self.parts[0].arch()
    }

    /// The encoder for a call that only a whole encoder runs, such as `what`.
    pub fn whole(&self, what: &str) -> Result<&Qwen3VlEncoder> {
        if self.method != EncoderMethod::Whole {
            bail!(
                "A {} text encoder does not run {what}: only a whole encoder does. Load it \
                 with the method single, or with exact:1:auto for the strategy",
                self.method.split()
            );
        }
        Ok(&self.parts[0])
    }

    /// `whole` for a call that changes what the encoder holds.
    pub fn whole_mut(&mut self, what: &str) -> Result<&mut Qwen3VlEncoder> {
        self.whole(what)?;
        Ok(&mut self.parts[0])
    }

    /// What connects the parts, made when there is none.
    fn connected(&mut self) -> Result<Arc<MultiGpuCommClique>> {
        if let Some(clique) = &self.clique {
            return Ok(Arc::clone(clique));
        }
        let backends = self.lanes.iter().map(|lane| Arc::clone(lane.backend())).collect();
        let clique = MultiGpuCommClique::new(backends, CLIQUE_RING_ELEMS, CLIQUE_LARGE_BYTES)
            .context("Could not connect the devices of a split text encoder")?;
        self.clique = Some(Arc::clone(&clique));
        Ok(clique)
    }

    /// The hidden states of `token_ids`, by the encoder's method.
    pub fn encode(&mut self, token_ids: &[i64], token_tags: &[i64]) -> Result<TextEncodeOutput> {
        if self.method == EncoderMethod::Whole {
            return self.parts[0].encode(token_ids, token_tags);
        }
        let clique = self.connected()?;
        let mut parts: Vec<(&Qwen3VlEncoder, &mut ExecutionContext)> =
            self.parts.iter().zip(self.lanes.iter_mut()).collect();
        if self.method == EncoderMethod::Pipeline {
            Qwen3VlEncoder::encode_pp_stages(&mut parts, &clique, false, token_ids, token_tags)
        } else {
            Qwen3VlEncoder::encode_tp_workgroup(&mut parts, &clique, token_ids, token_tags)
        }
    }

    /// Device memory each part holds, in the backends' order: its weights, its workspace
    /// and its share of what connects the parts.
    pub fn mapped_bytes_by_part(&self) -> Vec<usize> {
        (0..self.parts.len())
            .map(|part| {
                self.parts[part].mapped_vmm_bytes()
                    + self.lanes.get(part).map_or(0, |lane| lane.ws.mapped_bytes())
                    + self.clique.as_ref().map_or(0, |clique| clique.mapped_bytes(part))
            })
            .collect()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.mapped_bytes_by_part().into_iter().sum()
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.parts.iter().flat_map(Qwen3VlEncoder::host_weight_owners).collect()
    }

    pub fn is_parked(&self) -> bool {
        self.parts.iter().all(ParkableStage::is_parked)
    }

    /// Takes every part off its device and lets go of the workspaces and of what connects
    /// the parts. Returns the device bytes freed. The next prompt brings the parts back.
    pub fn park_to_host(&mut self) -> Result<usize> {
        let held = self.mapped_vmm_bytes();
        for part in &mut self.parts {
            part.park_to_host()?;
        }
        for lane in &mut self.lanes {
            lane.release_workspace()?;
        }
        self.clique = None;
        Ok(held - self.mapped_vmm_bytes())
    }

    /// Brings every part back to its device, each keeping `headroom_bytes` of it free.
    /// Returns the device bytes the parts hold then.
    pub fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = 0;
        for part in &mut self.parts {
            mapped += part.resume_on_gpu(headroom_bytes)?;
        }
        Ok(mapped)
    }

    /// What the encoder runs as.
    pub fn dispatch(&self) -> EncoderDispatch {
        let backends: Vec<&Arc<CudaBackend>> = match self.lanes.is_empty() {
            true => self.parts.iter().map(Qwen3VlEncoder::backend).collect(),
            false => self.lanes.iter().map(ExecutionContext::backend).collect(),
        };
        let cuda = |backend: &&Arc<CudaBackend>| backend.kind() == BackendKind::Cuda;
        let linked = |(at, backend): (usize, &&Arc<CudaBackend>)| {
            let (a, b) = (backend.device_ordinal(), backends[(at + 1) % backends.len()].device_ordinal());
            CudaBackend::can_access_peer(a, b) && CudaBackend::can_access_peer(b, a)
        };
        let handoff = if self.method == EncoderMethod::Whole {
            "none"
        } else if backends.iter().all(|backend| same_device(backend, backends[0])) {
            "device"
        } else if backends.iter().all(cuda) && backends.iter().enumerate().all(linked) {
            "peer"
        } else {
            "host"
        };
        let parts = self
            .parts
            .iter()
            .zip(&backends)
            .map(|(part, backend)| {
                let (first, end) = part.layer_range();
                EncoderPart {
                    device: backend.device_ordinal(),
                    backend: backend.kind().as_str(),
                    layers: [first, end],
                    rank: part.tp_config().is_sharded().then(|| part.tp_config().rank),
                }
            })
            .collect();
        let f32 = self.parts.iter().all(Qwen3VlEncoder::keeps_f32_activations);
        EncoderDispatch {
            method: self.method.as_str(),
            parts,
            handoff,
            activations: if f32 { "f32" } else { "bf16" },
        }
    }
}

/// Writes a Qwen language model of 4 layers, 4 query heads and 2 key heads of 16, a
/// width of 64, an MLP 128 wide and a vocabulary of 48 whose embedding is also its
/// output head, in BF16, for the tests of this crate and of the ones that load it as an
/// encoder or to generate.
#[doc(hidden)]
pub fn write_tiny_qwen(path: &Path) -> Result<()> {
    use dinkster_safetensors::{write_raw_safetensors, RawSafetensorEntry};
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut values = |count: usize, around: f32, spread: f32| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * 2);
        for _ in 0..count {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let unit = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            bytes.extend(half::bf16::from_f32(around + spread * unit).to_bits().to_le_bytes());
        }
        bytes
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![48, 64], values(48 * 64, 0.0, 1.0)),
        ("model.norm.weight".into(), vec![64], values(64, 1.0, 0.2)),
    ];
    for layer in 0..4 {
        let at = |name: &str| format!("model.layers.{layer}.{name}.weight");
        for (name, rows, cols) in [
            ("self_attn.q_proj", 64, 64),
            ("self_attn.k_proj", 32, 64),
            ("self_attn.v_proj", 32, 64),
            ("self_attn.o_proj", 64, 64),
            ("mlp.gate_proj", 128, 64),
            ("mlp.up_proj", 128, 64),
            ("mlp.down_proj", 64, 128),
        ] {
            tensors.push((at(name), vec![rows, cols], values(rows * cols, 0.0, 0.25)));
        }
        for (name, size) in [
            ("input_layernorm", 64),
            ("post_attention_layernorm", 64),
            ("self_attn.q_norm", 16),
            ("self_attn.k_norm", 16),
        ] {
            tensors.push((at(name), vec![size], values(size, 1.0, 0.2)));
        }
    }
    let entries: Vec<_> = tensors
        .iter()
        .map(|(name, shape, data)| RawSafetensorEntry { name, dtype: "BF16", shape, data })
        .collect();
    write_raw_safetensors(path, &[], &entries)
}

/// What the tests that load the tiny model share.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    pub(crate) fn tiny_qwen(test: &str) -> Scratch {
        let name = format!("tiny-qwen-{test}-{}.safetensors", std::process::id());
        let path = std::env::temp_dir().join(name);
        write_tiny_qwen(&path).unwrap();
        Scratch(path)
    }

    /// A file a test wrote, removed when the test ends.
    pub(crate) struct Scratch(pub(crate) std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Two backends to split a model over: on two devices where the machine has them,
    /// else both on the test device, or `None` where two cannot be opened on it. CUDA
    /// loads the modules of a second context on one device only with
    /// `CUDA_MODULE_LOADING=EAGER`.
    pub(crate) fn two_backends() -> Option<[Arc<CudaBackend>; 2]> {
        let open = |device| CudaBackend::new_on_device(device, 1 << 30).unwrap();
        let first = open(0);
        if first.kind() == BackendKind::Cuda && CudaBackend::device_count() > 1 {
            return Some([first, open(1)]);
        }
        let eager = std::env::var("CUDA_MODULE_LOADING").is_ok_and(|mode| mode == "EAGER");
        (first.kind() != BackendKind::Cuda || eager).then(|| [first, open(0)])
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{tiny_qwen, two_backends};
    use super::*;

    #[test]
    fn a_load_is_told_one_of_three_methods() {
        for (name, method) in [
            ("single", EncoderMethod::Whole),
            ("pp", EncoderMethod::Pipeline),
            ("tp", EncoderMethod::TensorParallel),
        ] {
            assert_eq!(EncoderMethod::parse(name).unwrap(), method);
            assert_eq!(method.as_str(), name);
        }
        for other in ["", "auto", "PP", "pipeline", "whole", "require:pp"] {
            let refused = EncoderMethod::parse(other).unwrap_err().to_string();
            assert!(refused.contains("expected single, pp or tp"), "{refused}");
        }
    }

    fn strategy(value: &str) -> EncoderStrategy {
        EncoderStrategy::parse(value).unwrap()
    }

    #[test]
    fn a_strategy_is_asked_in_the_words_of_a_samplers() {
        use EncoderMethod::{Pipeline, TensorParallel};
        let parsed = |value| {
            let s = strategy(value);
            (s.method, s.required, s.exact)
        };
        assert_eq!(parsed("auto"), (None, false, None));
        assert_eq!(parsed("pp"), (Some(Pipeline), false, None));
        assert_eq!(parsed("require:tp"), (Some(TensorParallel), true, None));
        assert_eq!(parsed("exact:1:auto"), (None, false, Some(1)));
        assert_eq!(parsed("exact:2:require:pp"), (Some(Pipeline), true, Some(2)));
        for (value, said) in [
            ("require:auto", "Choose a specific text encoder strategy to require"),
            ("exact:0:pp", "GPU count must be between 1 and 8"),
            ("exact:9:pp", "GPU count must be between 1 and 8"),
            ("exact:two:pp", "Invalid GPU count"),
            ("exact:2", "Expected exact:count:strategy"),
            ("require:exact:2:pp", "expected auto, pp or tp"),
            ("single", "expected auto, pp or tp"),
            ("ring", "expected auto, pp or tp"),
        ] {
            let refused = EncoderStrategy::parse(value).unwrap_err().to_string();
            assert!(refused.contains(said), "{value}: {refused}");
        }
    }

    /// An encoder of 50 layers, 16 query heads, 8 key heads and an MLP 1024 wide, 14
    /// units of weights.
    const SPLITS: EncoderTraits = EncoderTraits {
        name: "A Qwen3-VL text encoder",
        shape: Some(EncoderShape { layers: 50, divided: [16, 8, 1024] }),
        whole: 14,
    };
    const WHOLE_ONLY: EncoderTraits =
        EncoderTraits { name: "A T5 text encoder", shape: None, whole: 14 };

    fn selected(value: &str, traits: &EncoderTraits, budgets: &[usize]) -> (&'static str, Vec<usize>, String) {
        let selection = select_encoder(strategy(value), traits, budgets, true, |place| place + 10).unwrap();
        (selection.method.as_str(), selection.devices.clone(), selection.reason_naming(|place| place + 10))
    }

    fn refused(value: &str, traits: &EncoderTraits, budgets: &[usize]) -> String {
        select_encoder(strategy(value), traits, budgets, true, |place| place + 10).unwrap_err().to_string()
    }

    fn chose(method: &'static str, devices: &[usize], reason: &str) -> (&'static str, Vec<usize>, String) {
        (method, devices.to_vec(), reason.to_string())
    }

    #[test]
    fn auto_keeps_the_encoder_whole_on_a_device_that_holds_it() {
        assert_eq!(selected("auto", &SPLITS, &[16]), chose("single", &[0], ""));
        assert_eq!(selected("auto", &SPLITS, &[14, 16]), chose("single", &[0], ""));
        // Not the first device, when only a later one holds all of it.
        assert_eq!(selected("auto", &SPLITS, &[12, 24]), chose("single", &[1], ""));
        // One device that holds less streams the rest, as it does without a strategy.
        assert_eq!(selected("auto", &SPLITS, &[12]), chose("single", &[0], ""));
        assert_eq!(selected("exact:1:auto", &SPLITS, &[12, 12]), chose("single", &[0], ""));
    }

    #[test]
    fn auto_makes_a_pipeline_of_the_fewest_devices_that_hold_the_encoder_together() {
        assert_eq!(selected("auto", &SPLITS, &[12, 12]), chose("pp", &[0, 1], ""));
        assert_eq!(selected("auto", &SPLITS, &[12, 12, 12]), chose("pp", &[0, 1], ""));
        // Equal stages: a third of 14 fits in 5, half of it does not fit in 6 and 5.
        assert_eq!(selected("auto", &SPLITS, &[5, 6, 5]), chose("pp", &[0, 1, 2], ""));
        // The two with the most room, in the order they were offered.
        assert_eq!(selected("auto", &SPLITS, &[7, 2, 9]), chose("pp", &[0, 2], ""));
        // No number of equal stages keeps the encoder on these, so it stays whole on the
        // one with the most room.
        assert_eq!(selected("auto", &SPLITS, &[3, 4, 3]), chose("single", &[1], ""));
        // An encoder without a pipeline path stays whole whatever it is offered.
        assert_eq!(selected("auto", &WHOLE_ONLY, &[12, 12]), chose("single", &[0], ""));
        // Exactly two devices is a pipeline, also when one of them holds the encoder.
        assert_eq!(selected("exact:2:auto", &SPLITS, &[16, 16, 16]), chose("pp", &[0, 1], ""));
    }

    #[test]
    fn a_preferred_split_takes_the_offered_devices_or_falls_back_with_the_reason() {
        assert_eq!(selected("pp", &SPLITS, &[16, 16]), chose("pp", &[0, 1], ""));
        assert_eq!(selected("tp", &SPLITS, &[1, 1]), chose("tp", &[0, 1], ""));
        assert_eq!(
            selected("pp", &SPLITS, &[16]),
            chose("single", &[0], "one GPU is available to this text encoder")
        );
        assert_eq!(
            selected("tp", &SPLITS, &[16, 0]),
            chose("single", &[0], "GPU 11 was granted no memory")
        );
        // A device granted nothing is left out of a split the others still make.
        assert_eq!(
            selected("pp", &SPLITS, &[16, 0, 16]),
            chose("pp", &[0, 2], "GPU 11 was granted no memory")
        );
        assert_eq!(
            selected("pp", &WHOLE_ONLY, &[16, 16]),
            chose("single", &[0], "A T5 text encoder has no pipeline path in this runtime")
        );
        assert_eq!(
            selected("tp", &WHOLE_ONLY, &[16, 16]),
            chose("single", &[0], "A T5 text encoder has no tensor parallel path in this runtime")
        );
    }

    #[test]
    fn tensor_parallel_takes_as_many_ranks_as_divide_the_encoder() {
        let reason = "the encoder's attention heads and MLP width do not divide among 3 GPUs";
        assert_eq!(selected("tp", &SPLITS, &[9, 9, 9]), chose("tp", &[0, 1], reason));
        assert_eq!(selected("tp", &SPLITS, &[9; 4]), chose("tp", &[0, 1, 2, 3], ""));
        let odd = EncoderTraits {
            shape: Some(EncoderShape { layers: 50, divided: [15, 5, 1025] }),
            ..SPLITS
        };
        assert_eq!(
            selected("tp", &odd, &[9, 9]),
            chose("single", &[0], "the encoder's attention heads and MLP width do not divide among 2 GPUs")
        );
        // Devices that cannot add the ranks' parts together make no ranks.
        let selection = select_encoder(strategy("tp"), &SPLITS, &[9, 9], false, |place| place).unwrap();
        assert_eq!(selection.method, EncoderMethod::Whole);
        assert_eq!(selection.declined, Some(EncoderReason::NotCuda));
        let said = select_encoder(strategy("require:tp"), &SPLITS, &[9, 9], false, |place| place).unwrap_err().to_string();
        assert!(said.ends_with("tensor parallel ranks add their parts on CUDA devices"), "{said}");
    }

    #[test]
    fn a_pipeline_has_no_more_stages_than_the_encoder_has_layers() {
        let short = EncoderTraits {
            shape: Some(EncoderShape { layers: 2, divided: [16, 8, 1024] }),
            ..SPLITS
        };
        let reason = "the encoder's 2 layers make at most 2 pipeline stages";
        assert_eq!(selected("pp", &short, &[9, 9, 9]), chose("pp", &[0, 1], reason));
        let one = EncoderTraits { shape: Some(EncoderShape { layers: 1, divided: [16, 8, 1024] }), ..SPLITS };
        assert_eq!(
            selected("pp", &one, &[9, 9]),
            chose("single", &[0], "the encoder's 1 layers make at most 1 pipeline stages")
        );
    }

    #[test]
    fn a_required_split_or_an_exact_count_that_cannot_run_is_refused() {
        for (value, traits, budgets, said) in [
            ("require:pp", &SPLITS, &[16][..],
             "Cannot run required text encoder strategy pp: one GPU is available to this text encoder"),
            ("require:tp", &SPLITS, &[16, 0],
             "Cannot run required text encoder strategy tp: GPU 11 was granted no memory"),
            ("require:pp", &WHOLE_ONLY, &[16, 16],
             "Cannot run required text encoder strategy pp: A T5 text encoder has no pipeline path in this runtime"),
            ("require:tp", &WHOLE_ONLY, &[16, 16],
             "Cannot run required text encoder strategy tp: A T5 text encoder has no tensor parallel path in this runtime"),
            ("exact:2:pp", &SPLITS, &[16], "Requested exactly 2 GPUs, but only 1 have memory available"),
            ("exact:2:auto", &SPLITS, &[16, 0, 0], "Requested exactly 2 GPUs, but only 1 have memory available"),
            ("exact:2:auto", &WHOLE_ONLY, &[16, 16],
             "Requested exactly 2 GPUs, but single uses 1: A T5 text encoder has no pipeline path in this runtime"),
            ("exact:3:tp", &SPLITS, &[9, 9, 9],
             "Requested exactly 3 GPUs, but tp uses 2: the encoder's attention heads and MLP width do not divide among 3 GPUs"),
            ("exact:1:require:pp", &SPLITS, &[16, 16],
             "Cannot run required text encoder strategy pp: one GPU is available to this text encoder"),
            ("auto", &SPLITS, &[0, 0], "No offered device was granted memory for the text encoder"),
        ] {
            assert_eq!(refused(value, traits, budgets), said, "{value}");
        }
        // An exact count takes the first devices with memory and reports no limit.
        assert_eq!(selected("exact:2:require:pp", &SPLITS, &[0, 16, 16, 16]), chose("pp", &[1, 2], ""));
        assert_eq!(selected("exact:1:pp", &SPLITS, &[16, 16]),
                   chose("single", &[0], "one GPU is available to this text encoder"));
        // More devices than work together are left out of a split by name.
        assert_eq!(
            selected("tp", &SPLITS, &[9; 10]),
            chose("tp", &(0..8).collect::<Vec<_>>(), "at most 8 GPUs work together")
        );
    }

    #[test]
    fn a_pipeline_divides_the_layers_as_equally_as_they_divide() {
        assert_eq!(stage_layers(50, 2).unwrap(), [0..25, 25..50]);
        assert_eq!(stage_layers(8, 3).unwrap(), [0..2, 2..5, 5..8]);
        assert_eq!(stage_layers(3, 3).unwrap(), [0..1, 1..2, 2..3]);
        let refused = stage_layers(2, 3).unwrap_err().to_string();
        assert!(refused.contains("Give it at most 2 devices"), "{refused}");
    }

    const TOKENS: [i64; 9] = [3, 17, 40, 8, 8, 25, 1, 47, 12];

    fn encoded(group: &mut QwenEncoderGroup) -> Vec<f32> {
        group.encode(&TOKENS, &[1; 9]).unwrap().hidden_states
    }

    /// A pipeline computes the whole encoder's hidden states to the bit, however its
    /// layers are divided, also after it has left its devices and come back.
    #[test]
    fn a_pipeline_computes_what_the_whole_encoder_computes() {
        let _device = dinkster_hal::device_test_guard();
        let Some(backends) = two_backends() else { return };
        let file = tiny_qwen("pipeline");
        let path = &file.0;
        let load = |backends: &[Arc<CudaBackend>], method| {
            QwenEncoderGroup::load(backends, method, path, false).unwrap()
        };
        let mut whole = load(&backends[..1], EncoderMethod::Whole);
        let want = encoded(&mut whole);
        assert_eq!(want.len(), TOKENS.len() * 64);
        assert!(want.iter().all(|value| value.is_finite()) && want.iter().any(|&value| value != 0.0));
        let dispatch = whole.dispatch();
        assert_eq!((dispatch.method, dispatch.handoff, dispatch.parts.len()), ("single", "none", 1));
        assert_eq!(dispatch.parts[0].layers, [0, 4]);

        let mut pipeline = load(&backends, EncoderMethod::Pipeline);
        assert_eq!(encoded(&mut pipeline), want);
        let dispatch = pipeline.dispatch();
        let shared = same_device(&backends[0], &backends[1]);
        assert_eq!(dispatch.method, "pp");
        assert!(if shared { dispatch.handoff == "device" } else { dispatch.handoff != "none" });
        assert_eq!(dispatch.parts.iter().map(|part| part.layers).collect::<Vec<_>>(), [[0, 2], [2, 4]]);
        assert!(dispatch.parts.iter().all(|part| part.rank.is_none()));
        // Both stages hold their layers and their share of the pass on a device, and
        // give all of it back when the encoder is parked.
        let held = pipeline.mapped_bytes_by_part();
        assert!(held.len() == 2 && !pipeline.is_parked());
        assert_eq!(pipeline.park_to_host().unwrap(), held.iter().sum::<usize>());
        assert!(pipeline.is_parked());
        assert_eq!(pipeline.mapped_bytes_by_part(), [0, 0]);
        assert_eq!(encoded(&mut pipeline), want, "after parking");
        // Each stage keeps the layers it runs, so the stages hold on the host what the
        // whole encoder holds.
        let host = |group: &QwenEncoderGroup| -> usize {
            group.host_weight_owners().iter().map(|owner| owner.held_host_bytes()).sum()
        };
        if backends[0].computes_in_host_memory() {
            assert_eq!(host(&pipeline), host(&whole));
        }
    }

    /// Tensor parallel ranks add up to the whole encoder's hidden states within the
    /// rounding of their sums, on CUDA devices of their own.
    #[test]
    fn tensor_parallel_ranks_add_up_to_the_whole_encoder() {
        let _device = dinkster_hal::device_test_guard();
        let Some(backends) = two_backends() else { return };
        let file = tiny_qwen("ranks");
        let path = &file.0;
        let load = |backends: &[Arc<CudaBackend>], method| {
            QwenEncoderGroup::load(backends, method, path, false)
        };
        if backends[0].kind() != BackendKind::Cuda {
            let refused = load(&backends, EncoderMethod::TensorParallel).err().unwrap().to_string();
            assert!(refused.contains("CUDA devices only, or ask for pp"), "{refused}");
            return;
        }
        if same_device(&backends[0], &backends[1]) {
            let refused = load(&backends, EncoderMethod::TensorParallel).err().unwrap().to_string();
            assert!(refused.contains("two of the backends given are on one device"), "{refused}");
            return;
        }
        let want = encoded(&mut load(&backends[..1], EncoderMethod::Whole).unwrap());
        let mut ranks = load(&backends, EncoderMethod::TensorParallel).unwrap();
        let got = encoded(&mut ranks);
        let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
        for (&x, &y) in got.iter().zip(&want) {
            dot += x as f64 * y as f64;
            a += x as f64 * x as f64;
            b += y as f64 * y as f64;
        }
        let cosine = dot / (a.sqrt() * b.sqrt());
        assert!(got.len() == want.len() && cosine > 0.9999, "cosine {cosine}");
        let dispatch = ranks.dispatch();
        assert!(dispatch.method == "tp" && dispatch.handoff != "none" && dispatch.handoff != "device");
        let parts: Vec<_> = dispatch.parts.iter().map(|part| (part.rank, part.layers)).collect();
        assert_eq!(parts, [(Some(0), [0, 4]), (Some(1), [0, 4])]);
        let held = ranks.mapped_bytes_by_part();
        assert!(held.iter().all(|&bytes| bytes > 0), "{held:?}");
        assert_eq!(ranks.park_to_host().unwrap(), held.iter().sum::<usize>());
        assert_eq!(encoded(&mut ranks), got);
    }

    /// A call that declares tensor parallel ranks is counted the layers each rank packs
    /// for itself, and one that declares none the layers once, which is also what the
    /// stages of a pipeline keep between them.
    #[test]
    fn declared_tensor_parallel_ranks_are_counted_a_layout_each() {
        use crate::host_demand::WeightSpec;
        let file = tiny_qwen("demand");
        let declared = |tp_ranks| WeightSpec::Qwen3VlText { path: file.0.clone(), tp_ranks };
        let read_ahead = dinkster_safetensors::OpenFileReadAhead::host_capacity();
        let whole = declared(None).demand(None).unwrap();
        // Four layers, each in a host mapping of its own.
        let layer = whole.largest;
        assert!(layer > 0 && whole.streamed == 4 * layer && whole.total == whole.streamed + read_ahead);
        // Two ranks, each with its share of every layer in a mapping of its own. Between
        // them they hold no less than the whole encoder: the norms are in both. A rank's
        // layer is not compared with a whole one: of layers this small it is counted
        // the larger, for the room each of its linear layers is given beside its share.
        let split = declared(Some(2)).demand(None).unwrap();
        assert!(split.largest > 0);
        assert_eq!(split.streamed, 2 * 4 * split.largest);
        assert_eq!(split.total, split.streamed + read_ahead);
        assert!(split.streamed >= whole.streamed);
        assert_eq!((declared(None).tp_ranks(), declared(Some(2)).tp_ranks()), (None, Some(2)));
        // The same model declared for Qwen-Image is counted the same.
        let image = WeightSpec::Qwen25VlText { path: file.0.clone(), tp_ranks: Some(2) };
        assert_eq!(image.demand(None).unwrap().total, declared(Some(2)).demand(None).unwrap().total);
        for (ranks, said) in [
            (1, "tp_ranks names two"),
            (3, "does not divide"),
            (4, "does not divide"),
            (9, "Invalid tp_ranks"),
        ] {
            let refused = format!("{:#}", declared(Some(ranks)).demand(None).err().unwrap());
            assert!(refused.contains(said), "{ranks}: {refused}");
        }
    }

    /// A load that does not fit its method is refused before a weight is read, and says
    /// what to give it instead.
    #[test]
    fn a_load_that_does_not_fit_its_method_says_what_would() {
        let _device = dinkster_hal::device_test_guard();
        let file = tiny_qwen("refusals");
        let path = &file.0;
        let one = [CudaBackend::new_on_device(0, 1 << 30).unwrap()];
        let two = [Arc::clone(&one[0]), Arc::clone(&one[0])];
        let five: Vec<_> = (0..5).map(|_| Arc::clone(&one[0])).collect();
        let refused = |backends: &[Arc<CudaBackend>], method| {
            QwenEncoderGroup::load(backends, method, path, false).err().unwrap().to_string()
        };
        use EncoderMethod::{Pipeline, TensorParallel, Whole};
        for (said, expected) in [
            (refused(&two, Whole), "runs whole on one device and was given 2"),
            (refused(&one, Pipeline), "runs on 2 to 8 devices and was given 1"),
            (refused(&one, TensorParallel), "runs on 2 to 8 devices and was given 1"),
            (refused(&two, Pipeline), "is given a device twice"),
            (refused(&five, TensorParallel), "is given a device twice"),
        ] {
            assert!(said.contains(expected), "{said}");
        }
        // Calls only a whole encoder runs are refused on a split one by name.
        let whole = QwenEncoderGroup::load(&one, Whole, path, false).unwrap();
        whole.whole("a prompt with images").unwrap();
        if let Some(backends) = two_backends() {
            let mut pipeline = QwenEncoderGroup::load(&backends, Pipeline, path, false).unwrap();
            let said = pipeline.whole_mut("a prompt with images").err().unwrap().to_string();
            assert!(
                said.starts_with("A pipeline text encoder does not run a prompt with images"),
                "{said}"
            );
        }
    }
}
