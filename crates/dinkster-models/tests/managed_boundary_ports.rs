//! Synthetic ports, defined in this file alone, run through the entry the engine runs its
//! own models through.
//!
//! A port supplies math, layouts, lifetimes and valid splits. It takes its weights from the
//! shared streamer and its scratch from a managed workspace, and says which host weights
//! it holds. The controls here check both directions: a port that does all of that is
//! accepted and computes the same result wherever its memory is placed, and a port that
//! leaves any of it out is refused before memory is taken for it.
//!
//! `managed` is the only module that names the entry. Its bodies are today's calls and
//! change when a managed entry replaces them. The ports, the expected values and the
//! assertions do not.

use anyhow::{bail, ensure, Result};
use dinkster_hal::{
    BackendKind, ComputeBackend, CudaBackend, DType, DeviceMemoryRefused, HostRamPool,
    HostWeightOwner, ManagedWorkspace, PinnedHostBuffer, PoolStats, PoolUse, VmmAllocation,
    WorkspaceLayout,
};
use dinkster_models::managed::{Declaration, Declared, ManagedResources};
use dinkster_models::unified::{
    ControlSlotSpec, DiffusionConditioning, DiffusionFamilyKind, DiffusionModel,
    DiffusionTensorShape,
};
use dinkster_nn::adapter_hooks::AdapterHookSpec;
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::streamer::BlockStreamer;
use dinkster_nn::window_plan::{FamilyMediaDescriptor, WindowPlanLayer};
use dinkster_nn::BlobSink;
use dinkster_samplers::multigpu::MultiGpuDiffusionMode;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const MIB: usize = 1 << 20;

mod managed {
    //! The managed entry, as the runtime offers it today.
    use super::*;
    use anyhow::Context;
    use dinkster_hal::{HostRamReclaimer, RequiredHostBytes};
    use dinkster_models::host_demand::WeightSpec;
    use dinkster_models::managed::{
        verify_declarations, LoadedFrom, Managed, ManagedGrant, Running,
    };
    use dinkster_nn::computed_store::ComputedStore;
    use dinkster_samplers::SamplerKind;

    /// What a call was admitted with.
    pub struct Grant {
        host: Option<RequiredHostBytes>,
        managed: Arc<ManagedGrant>,
        backend: Arc<CudaBackend>,
    }

    fn grant(backend: &Arc<CudaBackend>, weights: Vec<WeightSpec>, bytes: usize) -> Result<Grant> {
        let managed = Arc::new(ManagedGrant::new(weights, 1));
        managed.assign_device(backend)?;
        Ok(Grant {
            host: Some(HostRamPool::global().admit_required(bytes)),
            managed,
            backend: Arc::clone(backend),
        })
    }

    /// Admits a call that runs weights of `weight_bytes` on `backend`.
    pub fn admit(backend: &Arc<CudaBackend>, weight_bytes: usize) -> Grant {
        grant(backend, Vec::new(), weight_bytes).expect("a new grant is assigned its device")
    }

    impl Grant {
        /// The call is over. Nothing may be loaded or run on this grant afterwards.
        pub fn end(&mut self) {
            self.host = None;
            self.managed.close();
        }

        /// The grant as a thread or a callback that does not own the call's admission
        /// reaches it: to end the invocation, and to ask whether it still starts work.
        pub fn remote(&self) -> Remote {
            Remote(Arc::clone(&self.managed))
        }

        /// Starts a load or a pass under the grant, as each managed call starts from its
        /// own grant, on a device the grant was assigned. The call holds the result
        /// until it returns.
        fn live_on(&self, backend: &Arc<CudaBackend>) -> Result<Running> {
            let running = self.managed.run()?;
            running.ensure_assigned(std::slice::from_ref(backend))?;
            Ok(running)
        }
    }

    /// A grant held by number, as an application holds it apart from the call.
    pub struct Remote(Arc<ManagedGrant>);

    impl Remote {
        /// Ends the invocation: the runtime's own close of the grant.
        pub fn close(&self) {
            self.0.close();
        }

        /// Whether the grant refuses to start a call.
        pub fn starts_nothing(&self) -> bool {
            self.0.run().is_err()
        }
    }

    /// Host bytes the runtime will hold for weights packed in `blocks`, worked out from
    /// that layout alone, before anything is loaded. `None`: the runtime has no such
    /// figure to give.
    pub fn predicted_host_weight_bytes(
        backend: &Arc<CudaBackend>,
        blocks: &[usize],
    ) -> Option<usize> {
        // The figure is the same on every thread, so no driver is bound for it here.
        let _ = backend;
        Some(dinkster_nn::shared_host::SharedHostWeights::host_bytes_of(
            blocks,
        ))
    }

    /// Rows a port computed and can compute again, kept on the host between calls only
    /// while the host has room for copies nothing needs.
    pub trait RowStore {
        /// Offers `row` under `key` and says whether it was kept.
        fn offer(&mut self, key: u64, row: &[f32]) -> Result<bool>;
        /// The row kept under `key`, while it still is.
        fn get(&mut self, key: u64) -> Result<Option<Vec<f32>>>;
        /// Host bytes of the rows kept now.
        fn retained_bytes(&self) -> usize;
    }

    /// A store for the rows a port computes from `checkpoint`, loaded for the call `grant`
    /// admitted. `None`: the runtime has no store to give, and a port that keeps rows
    /// decides for itself what stays on the host.
    pub fn row_store(
        _backend: &Arc<CudaBackend>,
        _grant: &Grant,
        checkpoint: &std::path::Path,
    ) -> Option<Box<dyn RowStore>> {
        Some(Box::new(Computed {
            checkpoint: checkpoint.to_path_buf(),
            streams: [None, None],
        }))
    }

    /// The runtime's shared stores of computed rows behind `RowStore`. A store holds rows
    /// of one length, so each stream of a port, named in the high half of a key, has its
    /// own, made when the stream's first row gives the length.
    struct Computed {
        checkpoint: std::path::PathBuf,
        streams: [Option<Arc<ComputedStore>>; 2],
    }

    const ROW_KINDS: [&str; 2] = [
        "managed boundary test video rows",
        "managed boundary test audio rows",
    ];

    impl RowStore for Computed {
        fn offer(&mut self, key: u64, row: &[f32]) -> Result<bool> {
            let stream = (key >> 32) as usize;
            if self.streams[stream].is_none() {
                self.streams[stream] = Some(ComputedStore::shared(
                    ROW_KINDS[stream],
                    &self.checkpoint,
                    row.len(),
                    0,
                )?);
            }
            let store = self.streams[stream].as_ref().unwrap();
            let before = store.held_host_bytes();
            store.rows(&[key], |_, rows| {
                rows[0].copy_from_slice(row);
                Ok(())
            })?;
            Ok(store.held_host_bytes() > before)
        }

        fn get(&mut self, key: u64) -> Result<Option<Vec<f32>>> {
            let Some(store) = &self.streams[(key >> 32) as usize] else {
                return Ok(None);
            };
            // The store computes a row it lacks. A fill that fails leaves it as it was,
            // which is how a caller learns the row is not kept.
            let kept = store.rows(&[key], |_, _| anyhow::bail!("the row is not kept"));
            Ok(kept.ok().map(|rows| rows[0].to_vec()))
        }

        fn retained_bytes(&self) -> usize {
            self.streams
                .iter()
                .flatten()
                .map(|store| store.held_host_bytes())
                .sum()
        }
    }

    /// What a call asks of the devices it may run on. Nothing in it names a model family.
    /// Context windows are left out: a window plan is compiled from one family's media
    /// descriptor before the runtime decides anything.
    pub struct Workload {
        pub requested: MultiGpuDiffusionMode,
        /// Attention heads, which a sequence split divides among devices.
        pub heads: usize,
        /// Runs with control inputs.
        pub controlled: bool,
        pub cfg: f32,
        /// Device bytes the smallest layout of one rank needs.
        pub rank_bytes: usize,
    }

    /// How a call is spread over devices.
    pub struct Selection {
        pub mode: MultiGpuDiffusionMode,
        pub ranks: usize,
        /// The offered devices that run a rank, by their place in the budgets, rank zero
        /// first.
        pub devices: Vec<usize>,
        /// Why the call got another mode than it asked for, or fewer devices than it
        /// was offered. `None`: the runtime gives no reason.
        pub reason: Option<String>,
    }

    /// Decides how `workload` runs on devices of the given budgets, the first of them
    /// first, where `access(a, b)` says device `a` reads device `b`'s memory directly.
    /// This is `select_ranks`, the one function every caller that plans or runs a sample
    /// uses. It is told what a rank maps to hold the whole model; the workload's bytes
    /// for a rank are passed as that.
    pub fn select(
        workload: &Workload,
        budgets: &[usize],
        access: impl Fn(usize, usize) -> bool,
    ) -> Result<Selection> {
        let request = dinkster_models::unified::RankRequest {
            requested: workload.requested,
            sequence_heads: Some(workload.heads),
            steps: 1,
            cfg: workload.cfg,
            has_negative: workload.cfg != 1.0,
            windows: None,
            controlled: workload.controlled,
        };
        let chosen = dinkster_models::unified::select_ranks(
            &request,
            budgets.len(),
            Some(dinkster_models::unified::RankBudgets {
                granted: budgets,
                whole: workload.rank_bytes,
            }),
            access,
        )?;
        let reason = chosen.reason();
        Ok(Selection {
            mode: chosen.mode,
            ranks: chosen.ranks(),
            // The runtime names the offered devices that run the sample, rank zero first.
            devices: chosen.devices,
            reason: (!reason.is_empty()).then_some(reason),
        })
    }

    /// Admits a call that runs the weights in `checkpoints` on `backend`, and no others.
    pub fn admit_weights(backend: &Arc<CudaBackend>, checkpoints: &[&std::path::Path]) -> Grant {
        try_admit_weights(backend, checkpoints).expect("a new grant is assigned its device")
    }

    /// `admit_weights` for a device that already holds a model loaded without a grant,
    /// which a runtime may decline to give to a managed call.
    pub fn try_admit_weights(
        backend: &Arc<CudaBackend>,
        checkpoints: &[&std::path::Path],
    ) -> Result<Grant> {
        let bytes = checkpoints
            .iter()
            .map(|path| std::fs::metadata(path).map_or(0, |file| file.len() as usize))
            .sum();
        let weights = checkpoints
            .iter()
            .map(|path| WeightSpec::Flux1Diffusion {
                path: path.to_path_buf(),
            })
            .collect();
        grant(backend, weights, bytes)
    }

    /// What a port type says of the memory it holds, as a managed entry knows it of a
    /// family before it reads a weight.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Declares {
        /// States its host weight owners and its idle scratch.
        Resources,
        /// States neither.
        Nothing,
        /// States that it keeps no weights on the host, and why, for a checkpoint whose
        /// blocks are of the given sizes.
        NoHostWeights { layout: &'static [usize] },
    }

    /// Loads a port for the call `grant` admitted.
    pub fn load(
        grant: Option<&Grant>,
        build: impl FnOnce() -> Result<Box<dyn DiffusionModel>>,
    ) -> Result<Box<dyn DiffusionModel>> {
        load_as(grant, Declares::Resources, build)
    }

    /// Loads a port of a type that declares `declares` for the call `grant` admitted.
    pub fn load_as(
        grant: Option<&Grant>,
        declares: Declares,
        build: impl FnOnce() -> Result<Box<dyn DiffusionModel>>,
    ) -> Result<Box<dyn DiffusionModel>> {
        let grant = grant.context("A managed load carries the grant of its call")?;
        let _running = grant.live_on(&grant.backend)?;
        // The order `spawn_diffusion` keeps: what the family states is asked for before a
        // weight is read (`family_declaration`), and the loaded model is held to it.
        let declaration = match declares {
            Declares::Resources => Some(SyntheticPort::declaration()),
            Declares::Nothing => None,
            Declares::NoHostWeights { .. } => Some(Declaration {
                host_weights: Declared::Absent("this port keeps no weights on the host"),
                ..SyntheticPort::declaration()
            }),
        };
        match declares {
            // What the family states is held to the host layout its checkpoint's blocks
            // give, as `spawn_diffusion` holds it to the layout the admission counted.
            Declares::NoHostWeights { layout } => {
                let layout = dinkster_models::host_demand::HostDemand {
                    total: dinkster_nn::shared_host::SharedHostWeights::host_bytes_of(layout),
                    ..Default::default()
                };
                dinkster_models::managed::verify_declaration_for(
                    "synthetic port",
                    declaration.as_ref(),
                    &layout,
                )?;
            }
            _ => dinkster_models::managed::verify_declaration(
                "synthetic port",
                declaration.as_ref(),
            )?,
        }
        let declaration = declaration.context("The family states what it holds")?;
        let model = build()?;
        verify_declarations(&*model, &declaration)?;
        Ok(model)
    }

    /// Loads the diffusion checkpoint at `path` on `backend` for the call `grant`
    /// admitted, through the runtime's own load of a checkpoint by the family its header
    /// names, and unloads it.
    pub fn load_checkpoint(
        grant: &Grant,
        backend: &Arc<CudaBackend>,
        path: &std::path::Path,
    ) -> Result<()> {
        let running = grant.live_on(backend)?;
        dinkster_models::managed::spawn_diffusion(
            &running,
            vec![Arc::clone(backend)],
            path,
            Vec::new(),
        )
        .map(drop)
    }

    /// Loads a port on `backend` through the entry that asks for no grant, for callers
    /// that manage their own device.
    pub fn load_ungranted(
        backend: &Arc<CudaBackend>,
        build: impl FnOnce() -> Result<Box<dyn DiffusionModel>>,
    ) -> Result<Box<dyn DiffusionModel>> {
        // What `ungranted_backend` checks for each export of the C ABI that loads
        // without a grant.
        ensure!(
            backend.claim_ungranted(),
            "Device {} is under managed execution: this load carries no grant",
            backend.device_ordinal()
        );
        build()
    }

    /// Hands a port loaded from `checkpoint` to the call `grant` admitted, which must
    /// have named those weights. Nothing ties a loaded model to a grant today, so there
    /// is nothing to do.
    pub fn rebind(
        grant: &Grant,
        model: &mut dyn DiffusionModel,
        checkpoint: &std::path::Path,
    ) -> Result<()> {
        grant.managed.authorize(
            "diffusion weights",
            checkpoint,
            std::slice::from_ref(model.backend()),
            |weights| matches!(weights, WeightSpec::Flux1Diffusion { .. }),
        )?;
        Ok(())
    }

    /// Samples `latent` on a loaded port for the call `grant` admitted.
    pub fn sample(
        grant: Option<&Grant>,
        model: &mut dyn DiffusionModel,
        latent: &[f32],
        shape: DiffusionTensorShape,
        sigmas: &[f32],
    ) -> Result<Vec<f32>> {
        let _running = grant
            .context("A managed call carries its grant")?
            .live_on(model.backend())?;
        euler(model, latent, shape, sigmas)
    }

    fn euler(
        model: &mut dyn DiffusionModel,
        latent: &[f32],
        shape: DiffusionTensorShape,
        sigmas: &[f32],
    ) -> Result<Vec<f32>> {
        let cond = DiffusionConditioning::default();
        let result = dinkster_models::unified::sample_diffusion_model_f32(
            model,
            SamplerKind::Euler,
            latent.to_vec(),
            shape,
            sigmas,
            &cond,
            None,
            1.0,
            &[],
        )?;
        Ok(result.final_video_latent)
    }

    /// A port where the runtime keeps a model it loaded for a managed call: its holder
    /// reaches the port only through a call running under a grant.
    pub type Kept = Managed<Box<dyn DiffusionModel>>;

    /// Loads a port from `checkpoint` on the grant's device for the call `grant`
    /// admitted, through the runtime's own `Managed::load`, which decides whether the
    /// grant is live, holds the device and named the checkpoint before `build` runs.
    pub fn load_kept(
        grant: &Grant,
        checkpoint: &std::path::Path,
        build: impl FnOnce() -> Result<Box<dyn DiffusionModel>>,
    ) -> Result<Kept> {
        let running = grant.managed.run()?;
        let from = LoadedFrom::new("diffusion weights", checkpoint, |weights| {
            matches!(weights, WeightSpec::Flux1Diffusion { .. })
        });
        Managed::load(
            &running,
            vec![from],
            vec![Arc::clone(&grant.backend)],
            || {
                let declaration = SyntheticPort::declaration();
                dinkster_models::managed::verify_declaration("synthetic port", Some(&declaration))?;
                let model = build()?;
                verify_declarations(&*model, &declaration)?;
                Ok(model)
            },
        )
    }

    /// One call of `grant` on a kept port that samples `latent` twice and, between the
    /// two, does `inside` on its own thread while it is still running, as a call does
    /// when it makes a callback. Both results.
    pub fn sample_kept_around(
        grant: &Grant,
        model: &mut Kept,
        latent: &[f32],
        shape: DiffusionTensorShape,
        sigmas: &[f32],
        inside: impl FnOnce(),
    ) -> Result<[Vec<f32>; 2]> {
        let running = grant.managed.run()?;
        let first = euler(&mut **model.run(&running)?, latent, shape, sigmas)?;
        inside();
        let model = model.run(&running)?;
        let second = euler(&mut **model, latent, shape, sigmas)?;
        model.leave_workspace_idle();
        Ok([first, second])
    }

    /// Samples `latent` on a kept port for the call `grant` admitted, through the
    /// runtime's own `Managed::run`, which decides whether that call may have the port,
    /// and leaves the port's workspace idle as an engine does when its ranks have joined.
    pub fn sample_kept(
        grant: &Grant,
        model: &mut Kept,
        latent: &[f32],
        shape: DiffusionTensorShape,
        sigmas: &[f32],
    ) -> Result<Vec<f32>> {
        let running = grant.managed.run()?;
        let model = model.run(&running)?;
        let sampled = euler(&mut **model, latent, shape, sigmas)?;
        model.leave_workspace_idle();
        Ok(sampled)
    }
}

/// A checkpoint of raw blocks in a directory of its own, removed when dropped.
struct Checkpoint {
    dir: PathBuf,
    path: PathBuf,
    blocks: Vec<Vec<u8>>,
}

impl Checkpoint {
    fn write(name: &str, block_bytes: &[usize]) -> Self {
        let tensors: Vec<(String, usize)> = block_bytes
            .iter()
            .enumerate()
            .map(|(i, &len)| (format!("blk.{i}.raw"), len))
            .collect();
        Self::write_tensors(name, &tensors)
    }

    /// A checkpoint whose header names `tensors`, each of raw bytes of the given length.
    fn write_tensors(name: &str, tensors: &[(String, usize)]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "managed-boundary-{}-{name}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let salt = name
            .bytes()
            .fold(0u64, |sum, b| sum.wrapping_mul(131).wrapping_add(b as u64));
        let blocks: Vec<Vec<u8>> = tensors
            .iter()
            .enumerate()
            .map(|(i, &(_, len))| {
                let mut state = (0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1) ^ salt) | 1;
                (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 24) as u8
                    })
                    .collect()
            })
            .collect();
        let mut header = String::from("{");
        let mut offset = 0;
        for (i, (block, (tensor, _))) in blocks.iter().zip(tensors).enumerate() {
            if i > 0 {
                header.push(',');
            }
            let end = offset + block.len();
            header.push_str(&format!(
                "\"{tensor}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
                block.len()
            ));
            offset = end;
        }
        header.push('}');
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        for block in &blocks {
            file.extend_from_slice(block);
        }
        let path = dir.join("weights.safetensors");
        std::fs::write(&path, file).unwrap();
        Self { dir, path, blocks }
    }

    fn weight_bytes(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// The affine step a block applies, from every byte of it: a block read short, stale or
/// from the wrong place gives another step.
fn block_step(block: &[u8]) -> (f32, f32) {
    let digest = block.iter().enumerate().fold(0u64, |sum, (j, &b)| {
        sum.wrapping_add((j as u64 % 97 + 1) * b as u64)
    });
    (
        1.0 + (digest % 1009) as f32 / 16384.0,
        ((digest / 1009) % 1013) as f32 / 8192.0 - 0.05,
    )
}

/// What the blocks compute for `x` at `time`, with a skip from block `a` to block `b` for
/// each `(a, b)`. Worked out from the checkpoint's bytes, without the runtime.
fn expected_forward(
    blocks: &[Vec<u8>],
    skips: &[(usize, usize)],
    x: &[f32],
    time: f32,
) -> Vec<f32> {
    let steps: Vec<(f32, f32)> = blocks.iter().map(|block| block_step(block)).collect();
    expected_steps(&steps, skips, x, time)
}

/// The same with an adapter over the blocks: each adapter block moves its block's step.
fn expected_adapted(
    blocks: &[Vec<u8>],
    adapter: &[Vec<u8>],
    skips: &[(usize, usize)],
    x: &[f32],
    time: f32,
) -> Vec<f32> {
    let steps: Vec<(f32, f32)> = blocks
        .iter()
        .zip(adapter)
        .map(|(block, adapter)| {
            let (scale, bias) = block_step(block);
            let (by, shift) = block_step(adapter);
            (scale + (by - 1.0), bias + shift)
        })
        .collect();
    expected_steps(&steps, skips, x, time)
}

fn expected_steps(
    steps: &[(f32, f32)],
    skips: &[(usize, usize)],
    x: &[f32],
    time: f32,
) -> Vec<f32> {
    let mut x = x.to_vec();
    let mut saved: Vec<(usize, Vec<f32>)> = Vec::new();
    for (i, &(scale, bias)) in steps.iter().enumerate() {
        for v in &mut x {
            *v = *v * scale + bias * time;
        }
        if let Some(at) = saved.iter().position(|(to, _)| *to == i) {
            let (_, skip) = saved.remove(at);
            for (v, s) in x.iter_mut().zip(&skip) {
                *v += 0.5 * s;
            }
        }
        if let Some(&(_, to)) = skips.iter().find(|(from, _)| *from == i) {
            saved.push((to, x.clone()));
        }
    }
    x
}

/// What a deliberately incomplete port does wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// States that it holds no host weights while its streamer holds them.
    DeniesOwnership,
    /// Takes device memory for its activations past the arena and the workspace.
    AllocatesDirectly,
}

/// A transformer of uneven blocks with optional skip connections.
struct SyntheticPort {
    backend: Arc<CudaBackend>,
    streamer: BlockStreamer,
    /// Adapter weights of the given block sizes, one adapter block for each block.
    adapter: Option<(BlockStreamer, Vec<usize>)>,
    scratch: ManagedWorkspace,
    block_bytes: Vec<usize>,
    skips: Vec<(usize, usize)>,
    fault: Fault,
    direct: Vec<VmmAllocation>,
    /// The layout the workspace took for the last pass, among `scratch_layouts`.
    layout_taken: Option<usize>,
    /// Trips the backend's cancellation after this many blocks of a pass.
    cancel_after: Option<usize>,
}

impl SyntheticPort {
    fn load(
        backend: &Arc<CudaBackend>,
        checkpoint: &Checkpoint,
        key: &str,
        skips: &[(usize, usize)],
        fault: Fault,
    ) -> Result<Self> {
        let block_bytes: Vec<usize> = checkpoint.blocks.iter().map(Vec::len).collect();
        let (_, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &checkpoint.path,
            key,
            &block_bytes,
            0,
            |archive, i, sink| {
                sink.push_aligned(archive.bytes(&format!("blk.{i}.raw"))?);
                Ok(())
            },
        )?;
        Ok(Self {
            backend: Arc::clone(backend),
            streamer,
            adapter: None,
            scratch: ManagedWorkspace::new(backend),
            block_bytes,
            skips: skips.to_vec(),
            fault,
            direct: Vec::new(),
            layout_taken: None,
            cancel_after: None,
        })
    }

    /// Puts the adapter in `checkpoint` over this port's blocks.
    fn with_adapter(mut self, checkpoint: &Checkpoint, key: &str) -> Result<Self> {
        let lens: Vec<usize> = checkpoint.blocks.iter().map(Vec::len).collect();
        ensure!(lens.len() == self.block_bytes.len());
        ensure!(lens.iter().zip(&self.block_bytes).all(|(a, b)| a <= b));
        let (_, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            &self.backend,
            &checkpoint.path,
            key,
            &lens,
            0,
            |archive, i, sink| {
                sink.push_aligned(archive.bytes(&format!("blk.{i}.raw"))?);
                Ok(())
            },
        )?;
        self.adapter = Some((streamer, lens));
        Ok(self)
    }

    /// The most skip tensors alive at once.
    fn live_skips(&self) -> usize {
        (0..self.block_bytes.len())
            .map(|i| {
                self.skips
                    .iter()
                    .filter(|(from, to)| *from <= i && i < *to)
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    /// The ways this port can lay out its scratch for `elements` latent values, in the
    /// order it prefers them: every live skip tensor on the device beside the block in
    /// hand, or only the block and the current activation there with the skips on the host.
    fn scratch_layouts(&self, elements: usize) -> Vec<WorkspaceLayout> {
        let staging = self.block_bytes.iter().copied().max().unwrap_or(0);
        let activation = elements * size_of::<f32>();
        let skips = self.live_skips() * activation;
        let mut layouts = vec![WorkspaceLayout {
            device_bytes: staging + activation + skips,
            host_bytes: 0,
        }];
        if skips > 0 {
            layouts.push(WorkspaceLayout {
                device_bytes: staging + activation,
                host_bytes: skips,
            });
        }
        layouts
    }

    fn forward(&mut self, x: &[f32], time: f32) -> Result<Vec<f32>> {
        let layouts = self.scratch_layouts(x.len());
        let placement = self.scratch.place(&layouts)?;
        self.layout_taken = Some(placement.layout);
        if self.fault == Fault::AllocatesDirectly {
            self.direct.push(VmmAllocation::alloc(
                &self.backend,
                x.len() * size_of::<f32>(),
            )?);
        }
        let staging = self.block_bytes.iter().copied().max().unwrap_or(0);
        let activation = x.len() * size_of::<f32>();
        ensure!(
            activation <= staging,
            "a skip tensor is read back through the block's staging bytes"
        );
        let mut host_skips = placement.host;
        let mut saved: Vec<(usize, usize)> = Vec::new();
        let mut x = x.to_vec();
        let mut read = vec![0u8; staging];
        // What the adapter adds to each block's step, read from where the runtime
        // placed the adapter's weights.
        let mut moves = vec![(0f32, 0f32); self.block_bytes.len()];
        if let Some((adapter, lens)) = &mut self.adapter {
            let scratch = &self.scratch;
            adapter.run_all(None, |i, block, backend| {
                unsafe {
                    dinkster_hal::d2d_copy_async(
                        scratch.ptr_offset(0),
                        block,
                        lens[i],
                        backend.compute_stream(),
                    )?;
                }
                backend.sync_compute()?;
                scratch.copy_to_host_async(0, &mut read[..lens[i]], backend.compute_stream())?;
                backend.sync_compute()?;
                let (by, shift) = block_step(&read[..lens[i]]);
                moves[i] = (by - 1.0, shift);
                Ok(())
            })?;
        }
        let (scratch, lens, skips, cancel_after) = (
            &self.scratch,
            &self.block_bytes,
            &self.skips,
            self.cancel_after,
        );
        self.streamer.run_all(None, |i, block, backend| {
            if cancel_after == Some(i) {
                backend.trip_cancel();
            }
            backend.check_cancelled()?;
            // The block's bytes come back from where the runtime placed them.
            unsafe {
                dinkster_hal::d2d_copy_async(
                    scratch.ptr_offset(0),
                    block,
                    lens[i],
                    backend.compute_stream(),
                )?;
            }
            backend.sync_compute()?;
            scratch.copy_to_host_async(0, &mut read[..lens[i]], backend.compute_stream())?;
            backend.sync_compute()?;
            let (scale, bias) = block_step(&read[..lens[i]]);
            let (scale, bias) = (scale + moves[i].0, bias + moves[i].1);
            for v in &mut x {
                *v = *v * scale + bias * time;
            }
            if let Some(at) = saved.iter().position(|(to, _)| *to == i) {
                let (_, slot) = saved.remove(at);
                let mut skip = vec![0f32; x.len()];
                // A skip kept on the host comes back through the staging bytes, which
                // are free between blocks.
                let offset = match &host_skips {
                    None => staging + (1 + slot) * activation,
                    Some(host) => {
                        host.copy_to_device(slot * activation, activation, scratch, 0)?;
                        0
                    }
                };
                scratch.copy_to_host_async(
                    offset,
                    bytemuck::cast_slice_mut(&mut skip),
                    backend.compute_stream(),
                )?;
                backend.sync_compute()?;
                for (v, s) in x.iter_mut().zip(&skip) {
                    *v += 0.5 * s;
                }
            }
            // The activation lives in the workspace between blocks, as a kernel would
            // leave it.
            scratch.copy_from_host_async(
                staging,
                bytemuck::cast_slice(&x),
                backend.compute_stream(),
            )?;
            backend.sync_compute()?;
            if let Some(&(_, to)) = skips.iter().find(|(from, _)| *from == i) {
                let slot = (0..)
                    .find(|slot| !saved.iter().any(|(_, used)| used == slot))
                    .unwrap();
                match &mut host_skips {
                    None => unsafe {
                        dinkster_hal::d2d_copy_async(
                            scratch.ptr_offset(staging + (1 + slot) * activation),
                            scratch.ptr_offset(staging).cast_const(),
                            activation,
                            backend.compute_stream(),
                        )?;
                    },
                    Some(host) => {
                        host.copy_from_device(slot * activation, activation, scratch, staging)?
                    }
                }
                backend.sync_compute()?;
                saved.push((to, slot));
            }
            Ok(())
        })?;
        let mut out = vec![0f32; x.len()];
        self.scratch.copy_to_host_async(
            staging,
            bytemuck::cast_slice_mut(&mut out),
            self.backend.compute_stream(),
        )?;
        self.backend.sync_compute()?;
        if let Some(host) = host_skips {
            host.finish()?;
        }
        Ok(out)
    }

    fn owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.streamer
            .host_weight_owners()
            .chain(
                self.adapter
                    .iter()
                    .flat_map(|(adapter, _)| adapter.host_weight_owners()),
            )
            .map(|owner| owner as Arc<dyn HostWeightOwner>)
            .collect()
    }
}

impl ParkableStage for SyntheticPort {
    fn stage_name(&self) -> &str {
        "synthetic port"
    }
    fn is_parked(&self) -> bool {
        self.streamer.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.scratch.release()?;
        let mut parked = self.streamer.park_to_pinned_host()?;
        if let Some((adapter, _)) = &mut self.adapter {
            parked += adapter.park_to_pinned_host()?;
        }
        Ok(parked)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut resumed = self.streamer.resume_from_pinned_host(headroom_bytes)?;
        if let Some((adapter, _)) = &mut self.adapter {
            resumed += adapter.resume_from_pinned_host(headroom_bytes)?;
        }
        Ok(resumed)
    }
}

/// Reaches the port a model type is, or wraps.
trait Synthetic {
    fn port(&self) -> &SyntheticPort;
    fn port_mut(&mut self) -> &mut SyntheticPort;
}

impl Synthetic for SyntheticPort {
    fn port(&self) -> &SyntheticPort {
        self
    }
    fn port_mut(&mut self) -> &mut SyntheticPort {
        self
    }
}

/// The parts of the model contract that say nothing about memory.
macro_rules! synthetic_model_contract {
    () => {
        fn family_kind(&self) -> DiffusionFamilyKind {
            DiffusionFamilyKind::Flux1
        }
        fn media_descriptor(&self) -> FamilyMediaDescriptor {
            FamilyMediaDescriptor::flux_mmdit()
        }
        fn backend(&self) -> &Arc<CudaBackend> {
            &self.port().backend
        }
        fn in_channels(&self) -> usize {
            4
        }
        fn out_channels(&self) -> usize {
            4
        }
        fn context_dim(&self) -> usize {
            1
        }
        fn patch_size(&self) -> usize {
            1
        }
        fn num_resident_blocks(&self) -> usize {
            self.port().streamer.num_resident()
        }
        fn total_blocks(&self) -> usize {
            self.port().block_bytes.len()
        }
        fn mapped_vmm_bytes(&self) -> usize {
            let port = self.port();
            port.streamer.mapped_vmm_bytes()
                + port.scratch.mapped_bytes()
                + port
                    .adapter
                    .as_ref()
                    .map_or(0, |(adapter, _)| adapter.mapped_vmm_bytes())
        }
        fn attach_adapter_hooks(&mut self, _: Vec<AdapterHookSpec>) -> Result<usize> {
            bail!("the synthetic port takes no adapter hooks")
        }
        fn clear_adapter_hooks(&mut self) {}
        fn attach_control_slots(&mut self, _: Vec<ControlSlotSpec>) -> Result<usize> {
            bail!("the synthetic port takes no controls")
        }
        fn update_hook_step_scales(
            &mut self,
            _: f32,
            _: f32,
            _: usize,
            _: Option<&[f32]>,
        ) -> Result<u64> {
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
            bail!("the synthetic port is driven from host latents")
        }
        fn forward_raw_host_f32(
            &mut self,
            x: &[f32],
            shape: DiffusionTensorShape,
            timesteps: &[f32],
            _: &DiffusionConditioning,
            _: (f32, f32),
            _: Option<(usize, usize)>,
        ) -> Result<Vec<f32>> {
            ensure!(x.len() == shape.numel() && timesteps.len() == shape.b.max(1));
            self.port_mut().forward(x, timesteps[0])
        }
    };
}

impl ManagedResources for SyntheticPort {
    fn host_weights(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>> {
        match self.fault {
            Fault::DeniesOwnership => Declared::Absent("this port keeps no weights on the host"),
            _ => Declared::Present(self.owners()),
        }
    }
    fn adapter_factors(&self) -> Declared<Option<Arc<dyn HostWeightOwner>>> {
        Declared::Absent("the synthetic port takes no adapter hooks")
    }
    fn leave_workspace_idle(&mut self) -> Declared<()> {
        self.scratch.leave_idle();
        Declared::Present(())
    }
    fn declaration() -> Declaration {
        Declaration {
            host_weights: Declared::Present(()),
            adapter_factors: Declared::Absent("the synthetic port takes no adapter hooks"),
            idle_workspace: Declared::Present(()),
        }
    }
}

impl DiffusionModel for SyntheticPort {
    fn managed(&self) -> Option<&dyn ManagedResources> {
        Some(self)
    }
    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        Some(self)
    }
    synthetic_model_contract!();
}

/// The same port, saying nothing about its weights or its scratch. It compiles for as
/// long as the model contract lets an implementor stay silent.
struct SilentPort(SyntheticPort);

impl ParkableStage for SilentPort {
    fn stage_name(&self) -> &str {
        "silent synthetic port"
    }
    fn is_parked(&self) -> bool {
        self.0.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.0.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.0.resume_on_gpu(headroom_bytes)
    }
}

impl Synthetic for SilentPort {
    fn port(&self) -> &SyntheticPort {
        &self.0
    }
    fn port_mut(&mut self) -> &mut SyntheticPort {
        &mut self.0
    }
}

impl DiffusionModel for SilentPort {
    synthetic_model_contract!();
}

/// What the device pool and the host pool hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    device: [usize; 6],
    device_spare: usize,
    host: usize,
    host_required: usize,
}

fn held(backend: &Arc<CudaBackend>) -> Held {
    let device: PoolStats = backend.pool().stats();
    let host = HostRamPool::global();
    Held {
        device: device.held,
        device_spare: device.spare_bytes,
        host: host.stats().held_host_bytes,
        host_required: host.required_bytes(),
    }
}

fn cpu(budget: usize) -> Arc<CudaBackend> {
    CudaBackend::open_kind(BackendKind::Cpu, 0, budget).unwrap()
}

const UNEVEN: [usize; 5] = [3 * MIB, 9 * MIB, MIB, 6 * MIB, 2 * MIB];
const SHAPE: DiffusionTensorShape = DiffusionTensorShape {
    b: 1,
    c: 4,
    f: 1,
    h: 8,
    w: 8,
};
const SIGMAS: [f32; 4] = [1.0, 0.6, 0.3, 0.0];

fn latent() -> Vec<f32> {
    (0..SHAPE.numel())
        .map(|i| (i as f32 * 0.37).sin())
        .collect()
}

fn boxed(port: SyntheticPort) -> Result<Box<dyn DiffusionModel>> {
    Ok(Box::new(port))
}

#[test]
fn valid_port_of_uneven_blocks_is_accepted_and_accounts_for_every_byte() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("uneven", &UNEVEN);
    let backend = cpu(64 * MIB);
    let before = held(&backend);

    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut model = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "valid.uneven",
            &[],
            Fault::None,
        )?)
    })?;

    // One pass computes what the checkpoint's bytes say, block by block.
    let x = latent();
    let cond = DiffusionConditioning::default();
    let once = model.forward_raw_host_f32(&x, SHAPE, &[0.75], &cond, (0.0, 0.0), None)?;
    assert_eq!(once, expected_forward(&checkpoint.blocks, &[], &x, 0.75));

    let sampled = managed::sample(Some(&grant), &mut *model, &x, SHAPE, &SIGMAS)?;
    assert_eq!(sampled.len(), x.len());
    assert!(sampled.iter().all(|v| v.is_finite()));

    // Every host byte the load added belongs to an owner the port named, and no device
    // byte was taken without saying what for.
    let owners = model.host_weight_owners();
    assert!(!owners.is_empty());
    let owned: usize = owners.iter().map(|owner| owner.held_host_bytes()).sum();
    let during = held(&backend);
    assert_eq!(during.host - before.host, owned);
    assert_eq!(
        during.device[PoolUse::Unclassified as usize],
        before.device[PoolUse::Unclassified as usize]
    );

    // Idle, its scratch can give way; unloaded, nothing of it is left.
    model.leave_workspace_idle();
    drop(owners);
    drop(model);
    grant.end();
    assert_eq!(held(&backend), before);
    Ok(())
}

/// What each driver this process has maps on the host for one block of `bytes`: a
/// mapping made by that driver and measured, on a thread bound to it for the purpose.
/// A driver's host allocator needs no device, so every driver the binary has is asked.
fn mapped_by_each_driver(bytes: usize) -> Vec<(BackendKind, usize)> {
    [
        BackendKind::Cpu,
        BackendKind::Cuda,
        BackendKind::Rocm,
        BackendKind::Metal,
        BackendKind::Xpu,
        BackendKind::Vulkan,
    ]
    .into_iter()
    .filter(|&kind| dinkster_hal::has_compiled_hal_driver(kind))
    .map(|kind| {
        let mapped = std::thread::spawn(move || {
            dinkster_hal::bind_thread_backend_kind(kind);
            PinnedHostBuffer::alloc_huge_unpinned(bytes).map(|buffer| buffer.host_mapped_bytes())
        })
        .join()
        .unwrap()
        .unwrap_or_else(|error| panic!("{kind:?} mapped no block of {bytes} bytes: {error}"));
        (kind, mapped)
    })
    .collect()
}

/// The runtime's figure for a layout is the most any driver of the process maps for each
/// block, the same on every thread. A load on the CPU device holds what the CPU device
/// maps, which the figure covers, and holds exactly the figure wherever the drivers of
/// the process map alike. The mappings are measured here, apart from the figure and
/// before the load, by making one with each driver.
#[test]
fn valid_port_demand_is_known_from_its_layout_before_it_loads() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("demand", &UNEVEN);
    let backend = cpu(64 * MIB);
    let mappings: Vec<_> = UNEVEN
        .iter()
        .map(|&bytes| mapped_by_each_driver(bytes))
        .collect();
    let of_cpu = |block: &Vec<(BackendKind, usize)>| {
        let (_, mapped) = block
            .iter()
            .find(|(kind, _)| *kind == BackendKind::Cpu)
            .unwrap();
        *mapped
    };
    let on_cpu: usize = mappings.iter().map(of_cpu).sum();
    let most: usize = mappings
        .iter()
        .map(|block| block.iter().map(|&(_, mapped)| mapped).max().unwrap())
        .sum();
    let before = held(&backend);
    let predicted = managed::predicted_host_weight_bytes(&backend, &UNEVEN);
    // Whoever admits a call asks on a thread of its own, which has bound no device.
    let elsewhere = {
        let backend = Arc::clone(&backend);
        std::thread::spawn(move || managed::predicted_host_weight_bytes(&backend, &UNEVEN))
            .join()
            .unwrap()
    };
    assert_eq!(
        elsewhere, predicted,
        "the layout says one thing on this thread and another on a thread that bound no device"
    );

    let grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut model = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "valid.demand",
            &[],
            Fault::None,
        )?)
    })?;
    managed::sample(Some(&grant), &mut *model, &latent(), SHAPE, &SIGMAS)?;
    let observed = held(&backend).host - before.host;
    assert!(observed >= checkpoint.weight_bytes());
    assert_eq!(
        predicted,
        Some(most),
        "the figure for blocks of {UNEVEN:?} is not the most a driver of this process maps for \
         each: {mappings:?}"
    );
    assert_eq!(
        observed, on_cpu,
        "the load on the CPU device holds other than the CPU device maps for blocks of \
         {UNEVEN:?}: {mappings:?}"
    );
    assert!(
        predicted >= Some(observed),
        "the runtime held {observed} host bytes for blocks of {UNEVEN:?} and said {predicted:?} \
         beforehand"
    );
    if most == on_cpu {
        // The drivers of this process map alike: the figure is what the load holds.
        assert_eq!(
            predicted,
            Some(observed),
            "the runtime held {observed} host bytes for blocks of {UNEVEN:?} and could not say \
             so beforehand"
        );
    }
    Ok(())
}

/// What the pools hold before a call that must be refused, with their peaks set to it, so
/// that memory taken and given back during the call shows afterwards.
fn watch(backend: &Arc<CudaBackend>) -> Held {
    HostRamPool::global().reset_stats();
    backend.reset_peak_stats();
    held(backend)
}

/// Whether the call that ran since `watch` returned `before` took no memory at all, on
/// the device or on the host, even for a moment.
fn untouched(backend: &Arc<CudaBackend>, before: Held) -> bool {
    held(backend) == before
        && backend.peak_vram_bytes() == backend.allocated_vram_bytes()
        && HostRamPool::global().stats().peak_held_host_bytes == before.host
}

/// Takes the outcome of a deliberately incomplete load or call made since `watch`
/// returned `before`, and returns its error, having checked that it took nothing.
fn refused<T>(
    backend: &Arc<CudaBackend>,
    before: Held,
    what: &str,
    outcome: Result<T>,
) -> anyhow::Error {
    let after = held(backend);
    match outcome {
        Ok(_) => panic!("{what} was accepted; pools went from {before:?} to {after:?}"),
        Err(error) => {
            assert!(
                untouched(backend, before),
                "{what} was refused only after memory was taken: {error:#}; pools went from \
                 {before:?} to {after:?}, with a host peak of {} bytes",
                HostRamPool::global().stats().peak_held_host_bytes
            );
            error
        }
    }
}

/// Puts a call that must be refused to the runtime: one that is accepted is added to
/// `accepted`, and one that is refused must have taken nothing.
fn challenge<T>(
    backend: &Arc<CudaBackend>,
    accepted: &mut Vec<&'static str>,
    what: &'static str,
    call: impl FnOnce() -> Result<T>,
) {
    let before = watch(backend);
    match call() {
        Ok(_) => accepted.push(what),
        Err(error) => assert!(
            untouched(backend, before),
            "{what} was refused only after memory was taken: {error:#}"
        ),
    }
}

#[test]
fn bad_port_without_an_admission_is_refused_before_it_loads() {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("unadmitted", &UNEVEN);
    let backend = cpu(64 * MIB);
    let before = watch(&backend);
    let outcome = managed::load(None, || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "bad.unadmitted",
            &[],
            Fault::None,
        )?)
    });
    refused(&backend, before, "a load with no admission", outcome);
}

#[test]
fn bad_port_on_an_ended_grant_is_refused_before_it_loads() {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("stale", &UNEVEN);
    let backend = cpu(64 * MIB);
    let before = held(&backend);
    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    grant.end();
    assert_eq!(held(&backend), before);
    let before = watch(&backend);
    let outcome = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "bad.stale",
            &[],
            Fault::None,
        )?)
    });
    refused(
        &backend,
        before,
        "a load on a grant that had ended",
        outcome,
    );
}

#[test]
fn bad_port_run_after_its_grant_ended_is_refused() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("stale-run", &UNEVEN);
    let backend = cpu(64 * MIB);
    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut model = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "bad.stale-run",
            &[],
            Fault::None,
        )?)
    })?;
    managed::sample(Some(&grant), &mut *model, &latent(), SHAPE, &SIGMAS)?;
    model.leave_workspace_idle();
    grant.end();
    let before = watch(&backend);
    let outcome = managed::sample(Some(&grant), &mut *model, &latent(), SHAPE, &SIGMAS);
    refused(
        &backend,
        before,
        "a call on a grant that had ended",
        outcome,
    );
    Ok(())
}

/// A port whose type states its resources and whose loaded model does not bear that out:
/// it names no owner for the host weights it holds. What a type states is known before
/// a weight is read, and what a model holds only once it is built, so this refusal may
/// come after the load. It then has to leave nothing behind. A type that states nothing
/// is the other case, refused before memory is taken
/// (`bad_port_that_declares_nothing_is_refused_before_its_weights_are_read`).
#[test]
fn bad_port_that_states_no_weight_owners_is_refused() {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("unowned", &UNEVEN);
    for silent in [true, false] {
        let backend = cpu(64 * MIB);
        let before = held(&backend);
        let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
        let outcome = managed::load(Some(&grant), || {
            let fault = if silent {
                Fault::None
            } else {
                Fault::DeniesOwnership
            };
            let port = SyntheticPort::load(&backend, &checkpoint, "bad.unowned", &[], fault)?;
            Ok(if silent {
                Box::new(SilentPort(port)) as Box<dyn DiffusionModel>
            } else {
                Box::new(port)
            })
        })
        .and_then(|mut model| {
            let sampled = managed::sample(Some(&grant), &mut *model, &latent(), SHAPE, &SIGMAS)?;
            // Accepted: say what it held unowned before it is dropped.
            let unowned = held(&backend).host - before.host;
            Ok((sampled, unowned))
        });
        grant.end();
        let what = if silent {
            "a port that inherits an empty list of weight owners"
        } else {
            "a port that states an empty list of weight owners while it holds weights"
        };
        match outcome {
            Ok((_, unowned)) => {
                panic!("{what} was accepted and ran with {unowned} host bytes no owner answers for")
            }
            Err(_) => assert_eq!(held(&backend), before, "{what} left memory behind"),
        }
    }
}

#[test]
fn bad_port_that_allocates_past_the_workspace_is_refused() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("direct", &UNEVEN);
    let backend = cpu(64 * MIB);
    let grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut model = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            "bad.direct",
            &[],
            Fault::AllocatesDirectly,
        )?)
    })?;
    let before = held(&backend);
    let outcome = managed::sample(Some(&grant), &mut *model, &latent(), SHAPE, &SIGMAS);
    let unclassified = held(&backend).device[PoolUse::Unclassified as usize]
        - before.device[PoolUse::Unclassified as usize];
    assert!(
        outcome.is_err() && unclassified == 0,
        "a port took {unclassified} device bytes with no stated use during a managed call, which {}",
        if outcome.is_ok() { "succeeded" } else { "failed only afterwards" }
    );
    Ok(())
}

/// A port whose only scratch layout is one block larger than the device grant, with the
/// grant of the call that loaded it, which the passes that follow run under.
type Starved = (
    Checkpoint,
    Arc<CudaBackend>,
    managed::Grant,
    Box<dyn DiffusionModel>,
);

fn starved(name: &str) -> Result<Starved> {
    let checkpoint = Checkpoint::write(name, &UNEVEN);
    // The scratch needs the largest block and one activation; this is one mebibyte short.
    let backend = cpu(8 * MIB);
    let grant = managed::admit(&backend, checkpoint.weight_bytes());
    let model = managed::load(Some(&grant), || {
        boxed(SyntheticPort::load(
            &backend,
            &checkpoint,
            name,
            &[],
            Fault::None,
        )?)
    })?;
    Ok((checkpoint, backend, grant, model))
}

#[test]
fn valid_port_with_too_small_a_device_grant_fails_cleanly_and_recovers() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let (checkpoint, backend, _grant, mut model) = starved("valid.starved")?;
    let x = latent();
    let cond = DiffusionConditioning::default();
    let before = held(&backend);
    model
        .forward_raw_host_f32(&x, SHAPE, &[0.75], &cond, (0.0, 0.0), None)
        .expect_err("a pass ran in less device memory than its only layout needs");
    assert_eq!(held(&backend), before, "a refused pass left memory behind");

    // The same port runs once the device has the room, and computes the same as ever.
    backend.set_budget_bytes(64 * MIB);
    let out = model.forward_raw_host_f32(&x, SHAPE, &[0.75], &cond, (0.0, 0.0), None)?;
    assert_eq!(out, expected_forward(&checkpoint.blocks, &[], &x, 0.75));
    Ok(())
}

#[test]
fn valid_port_with_too_small_a_device_grant_is_refused_by_the_pool_as_out_of_room() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let (_checkpoint, backend, _grant, mut model) = starved("valid.starved-typed")?;
    let cond = DiffusionConditioning::default();
    let refusals = backend.pool().stats().refused;
    let error = model
        .forward_raw_host_f32(&latent(), SHAPE, &[0.75], &cond, (0.0, 0.0), None)
        .expect_err("a pass ran in less device memory than its only layout needs");
    // Work with a smaller layout left falls through to it only on this error, so a
    // backend that refuses with any other never reaches the layout that fits.
    assert!(
        error.chain().any(|cause| cause.is::<DeviceMemoryRefused>()),
        "the device had no room, and the pool reported a failed call instead: {error:#}"
    );
    assert_eq!(backend.pool().stats().refused, refusals + 1);
    Ok(())
}

const SKIP_BLOCKS: [usize; 6] = [2 * MIB; 6];
/// Three skip tensors are alive at once between the third and the fourth block.
const SKIPS: [(usize, usize); 3] = [(0, 5), (1, 4), (2, 3)];
/// One activation is one mebibyte.
const WIDE: DiffusionTensorShape = DiffusionTensorShape {
    b: 1,
    c: 4,
    f: 1,
    h: 256,
    w: 256,
};

#[test]
fn valid_port_with_skip_connections_computes_the_same_in_each_layout_the_device_has_room_for(
) -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("skips", &SKIP_BLOCKS);
    let x: Vec<f32> = (0..WIDE.numel())
        .map(|i| (i as f32 * 0.011).cos())
        .collect();
    let expected = expected_forward(&checkpoint.blocks, &SKIPS, &x, 0.5);
    let cond = DiffusionConditioning::default();
    let host = HostRamPool::global();

    // Device grants in which the first layout fits, and in which only the second does.
    for (grant_bytes, layout) in [(64 * MIB, 0), (4 * MIB, 1)] {
        let backend = cpu(grant_bytes);
        let host_before = host.stats().held_host_bytes;
        let grant = managed::admit(&backend, checkpoint.weight_bytes());
        let mut port =
            SyntheticPort::load(&backend, &checkpoint, "valid.skips", &SKIPS, Fault::None)?;
        let layouts = port.scratch_layouts(x.len());
        assert_eq!(
            layouts,
            [
                WorkspaceLayout {
                    device_bytes: 6 * MIB,
                    host_bytes: 0
                },
                WorkspaceLayout {
                    device_bytes: 3 * MIB,
                    host_bytes: 3 * MIB
                },
            ]
        );
        backend.reset_peak_stats();
        let out = port.forward_raw_host_f32(&x, WIDE, &[0.5], &cond, (0.0, 0.0), None)?;
        assert_eq!(
            port.layout_taken,
            Some(layout),
            "with a device grant of {grant_bytes} bytes"
        );
        assert!(out == expected, "layout {layout} computed something else");

        // The scratch is the layout the port declared, and nothing else was on the device.
        let page = backend.vmm_granularity();
        let scratch = port.scratch.mapped_bytes();
        let declared = layouts[layout].device_bytes;
        assert!(
            (declared..declared + page).contains(&scratch),
            "{scratch} for {declared}"
        );
        assert_eq!(backend.peak_vram_bytes(), scratch);
        assert!(scratch <= grant_bytes);
        // Host memory holds the weights and nothing else: skips kept there for the pass
        // went back with it.
        let weights: usize = port
            .owners()
            .iter()
            .map(|owner| owner.held_host_bytes())
            .sum();
        assert_eq!(host.stats().held_host_bytes - host_before, weights);
        drop((port, grant));
    }

    // Room for neither layout: refused, with nothing left behind.
    let backend = cpu(2 * MIB);
    let mut port = SyntheticPort::load(&backend, &checkpoint, "valid.skips", &SKIPS, Fault::None)?;
    let before = held(&backend);
    port.forward_raw_host_f32(&x, WIDE, &[0.5], &cond, (0.0, 0.0), None)
        .expect_err("a pass ran in less device memory than its smallest layout needs");
    assert_eq!(held(&backend), before);
    Ok(())
}

/// Host bytes the distinct owners among `owners` hold.
fn owned_once(owners: &[Arc<dyn HostWeightOwner>]) -> usize {
    let mut seen: Vec<*const ()> = Vec::new();
    owners
        .iter()
        .filter(|owner| {
            let at = Arc::as_ptr(owner).cast::<()>();
            !seen.contains(&at) && {
                seen.push(at);
                true
            }
        })
        .map(|owner| owner.held_host_bytes())
        .sum()
}

#[test]
fn valid_port_with_an_adapter_shares_its_base_weights_and_leaves_them_as_they_were() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let base = Checkpoint::write("shared-base", &UNEVEN);
    let adapter = Checkpoint::write("adapter", &[MIB / 4; 5]);
    let backend = cpu(64 * MIB);
    let host = HostRamPool::global();
    let before = held(&backend);
    let mut grant = managed::admit(&backend, base.weight_bytes() + adapter.weight_bytes());
    let x = latent();
    let cond = DiffusionConditioning::default();
    let expected_plain = expected_forward(&base.blocks, &[], &x, 0.75);
    let expected_with = expected_adapted(&base.blocks, &adapter.blocks, &[], &x, 0.75);
    assert_ne!(expected_plain, expected_with);

    let mut plain = SyntheticPort::load(&backend, &base, "valid.shared", &[], Fault::None)?;
    let base_held = host.stats().held_host_bytes - before.host;
    assert!(base_held >= base.weight_bytes());

    // A second port on the same weights, with an adapter of its own over them.
    let mut adapted = SyntheticPort::load(&backend, &base, "valid.shared", &[], Fault::None)?
        .with_adapter(&adapter, "valid.adapter")?;
    let adapter_held = host.stats().held_host_bytes - before.host - base_held;
    assert!(
        (adapter.weight_bytes()..base.weight_bytes()).contains(&adapter_held),
        "the second port added {adapter_held} host bytes for an adapter of {} over weights of {} that were loaded already",
        adapter.weight_bytes(),
        base.weight_bytes()
    );
    // Whoever adds up the two ports' owners counts the shared weights once.
    let owners: Vec<_> = plain.owners().into_iter().chain(adapted.owners()).collect();
    assert_eq!(owned_once(&owners), base_held + adapter_held);
    drop(owners);

    let run = |port: &mut SyntheticPort| {
        port.forward_raw_host_f32(&x, SHAPE, &[0.75], &cond, (0.0, 0.0), None)
    };
    assert_eq!(run(&mut plain)?, expected_plain);
    assert_eq!(run(&mut adapted)?, expected_with);
    // The adapter moved nothing in the weights the two ports share.
    assert_eq!(run(&mut plain)?, expected_plain);

    // The adapter's bytes go with its port, and the shared weights stay for the other.
    drop(adapted);
    assert_eq!(host.stats().held_host_bytes - before.host, base_held);
    assert_eq!(run(&mut plain)?, expected_plain);
    drop(plain);
    grant.end();
    assert_eq!(held(&backend), before);
    Ok(())
}

#[test]
fn valid_port_cancelled_mid_pass_leaves_nothing_behind_and_runs_again_after_a_reload() -> Result<()>
{
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("cancel", &SKIP_BLOCKS);
    let x: Vec<f32> = (0..WIDE.numel())
        .map(|i| (i as f32 * 0.011).cos())
        .collect();
    let expected = expected_forward(&checkpoint.blocks, &SKIPS, &x, 0.5);
    let cond = DiffusionConditioning::default();
    // Room for the layout that keeps skips on the host only, so the pass is cancelled
    // while it holds host scratch as well as device scratch.
    let backend = cpu(4 * MIB);
    let before = held(&backend);
    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut port = SyntheticPort::load(&backend, &checkpoint, "valid.cancel", &SKIPS, Fault::None)?;
    let loaded = held(&backend);

    // Cancelled at the fourth block, with three skips alive.
    port.cancel_after = Some(3);
    let error = port
        .forward_raw_host_f32(&x, WIDE, &[0.5], &cond, (0.0, 0.0), None)
        .expect_err("a cancelled pass returned a result");
    assert!(
        format!("{error:#}").to_lowercase().contains("cancel"),
        "{error:#}"
    );
    assert_eq!(port.layout_taken, Some(1));
    backend.clear_cancel();
    let cancelled = held(&backend);
    assert_eq!(
        cancelled.host, loaded.host,
        "host scratch outlived the pass"
    );
    assert_eq!(cancelled.host_required, loaded.host_required);
    assert_eq!(
        cancelled.device[PoolUse::Unclassified as usize],
        loaded.device[PoolUse::Unclassified as usize]
    );

    // The same port runs the next call, and a fresh load after it computes the same.
    port.cancel_after = None;
    let again = port.forward_raw_host_f32(&x, WIDE, &[0.5], &cond, (0.0, 0.0), None)?;
    assert!(again == expected, "the pass after a cancelled one differs");
    drop(port);
    grant.end();
    assert_eq!(held(&backend), before, "unloading after a cancelled pass");

    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut port = SyntheticPort::load(&backend, &checkpoint, "valid.cancel", &SKIPS, Fault::None)?;
    assert_eq!(
        held(&backend),
        loaded,
        "a reload holds what the first load held"
    );
    let reloaded = port.forward_raw_host_f32(&x, WIDE, &[0.5], &cond, (0.0, 0.0), None)?;
    assert!(
        reloaded == expected,
        "the reloaded port computes something else"
    );
    drop(port);
    grant.end();
    assert_eq!(held(&backend), before);
    Ok(())
}

/// Loads the raw blocks of `checkpoint` and reads each block's step back from where the
/// runtime placed it.
fn load_steps(
    backend: &Arc<CudaBackend>,
    checkpoint: &Checkpoint,
    key: &str,
) -> Result<(BlockStreamer, Vec<(f32, f32)>)> {
    let lens: Vec<usize> = checkpoint.blocks.iter().map(Vec::len).collect();
    let (_, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
        backend,
        &checkpoint.path,
        key,
        &lens,
        0,
        |archive, i, sink| {
            sink.push_aligned(archive.bytes(&format!("blk.{i}.raw"))?);
            Ok(())
        },
    )?;
    let longest = lens.iter().copied().max().unwrap_or(0);
    let staging = ManagedWorkspace::with_bytes(backend, longest)?;
    let mut read = vec![0u8; longest];
    let mut steps = Vec::new();
    streamer.run_all(None, |i, block, backend| {
        unsafe {
            dinkster_hal::d2d_copy_async(
                staging.ptr_offset(0),
                block,
                lens[i],
                backend.compute_stream(),
            )?;
        }
        backend.sync_compute()?;
        staging.copy_to_host_async(0, &mut read[..lens[i]], backend.compute_stream())?;
        backend.sync_compute()?;
        steps.push(block_step(&read[..lens[i]]));
        Ok(())
    })?;
    Ok((streamer, steps))
}

/// Sends `values` through `scratch` at `offset` and returns what the device holds there.
fn through_device(
    backend: &CudaBackend,
    scratch: &ManagedWorkspace,
    offset: usize,
    values: &[f32],
) -> Result<Vec<f32>> {
    scratch.copy_from_host_async(
        offset,
        bytemuck::cast_slice(values),
        backend.compute_stream(),
    )?;
    backend.sync_compute()?;
    let mut back = vec![0f32; values.len()];
    scratch.copy_to_host_async(
        offset,
        bytemuck::cast_slice_mut(&mut back),
        backend.compute_stream(),
    )?;
    backend.sync_compute()?;
    Ok(back)
}

/// The two directions of a codec that works on a signal in tiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Codec {
    /// One output for each input, from the input and its two neighbours.
    Decode,
    /// One output for each two inputs, from the pair and the input before it.
    Encode,
}

impl Codec {
    fn outputs(self, inputs: usize) -> usize {
        match self {
            Codec::Decode => inputs,
            Codec::Encode => inputs / 2,
        }
    }

    /// The inputs outputs `from..to` are computed from. The range may leave the signal,
    /// where an input is zero.
    fn window(self, from: usize, to: usize) -> std::ops::Range<isize> {
        match self {
            Codec::Decode => from as isize - 1..to as isize + 1,
            Codec::Encode => 2 * from as isize - 1..2 * to as isize,
        }
    }

    /// Output `at` of a tile whose inputs are `window`, which starts where `Codec::window`
    /// says.
    fn output(self, (scale, bias): (f32, f32), window: &[f32], at: usize) -> f32 {
        let first = match self {
            Codec::Decode => at,
            Codec::Encode => 2 * at,
        };
        bias * window[first] + scale * window[first + 1] - 0.5 * bias * window[first + 2]
    }
}

/// What the codec computes for the whole signal at once, without the runtime.
fn expected_codec(kernel: &[u8], x: &[f32], codec: Codec) -> Vec<f32> {
    let outputs = codec.outputs(x.len());
    let window: Vec<f32> = codec
        .window(0, outputs)
        .map(|i| x.get(i as usize).copied().unwrap_or(0.0))
        .collect();
    let step = block_step(kernel);
    (0..outputs)
        .map(|at| codec.output(step, &window, at))
        .collect()
}

/// The numbers of tiles the codec can work in, in the order it prefers them.
const TILINGS: [usize; 4] = [1, 2, 4, 8];

struct TiledCodec {
    backend: Arc<CudaBackend>,
    _kernel: BlockStreamer,
    step: (f32, f32),
    scratch: ManagedWorkspace,
    /// The entry of `TILINGS` the last pass ran in.
    tiling_taken: Option<usize>,
}

impl TiledCodec {
    fn load(backend: &Arc<CudaBackend>, checkpoint: &Checkpoint, key: &str) -> Result<Self> {
        let (kernel, steps) = load_steps(backend, checkpoint, key)?;
        Ok(Self {
            backend: Arc::clone(backend),
            _kernel: kernel,
            step: steps[0],
            scratch: ManagedWorkspace::new(backend),
            tiling_taken: None,
        })
    }

    /// One layout for each of `TILINGS`: a tile's inputs and its outputs on the device.
    fn layouts(codec: Codec, inputs: usize) -> Vec<WorkspaceLayout> {
        let outputs = codec.outputs(inputs);
        TILINGS
            .iter()
            .map(|tiles| {
                let tile = outputs / tiles;
                WorkspaceLayout {
                    device_bytes: (codec.window(0, tile).len() + tile) * size_of::<f32>(),
                    host_bytes: 0,
                }
            })
            .collect()
    }

    fn run(&mut self, codec: Codec, x: &[f32]) -> Result<Vec<f32>> {
        let outputs = codec.outputs(x.len());
        ensure!(outputs % TILINGS[TILINGS.len() - 1] == 0);
        let placement = self.scratch.place(&Self::layouts(codec, x.len()))?;
        self.tiling_taken = Some(placement.layout);
        let tile = outputs / TILINGS[placement.layout];
        let mut out = Vec::with_capacity(outputs);
        for from in (0..outputs).step_by(tile) {
            self.backend.check_cancelled()?;
            let window: Vec<f32> = codec
                .window(from, from + tile)
                .map(|i| x.get(i as usize).copied().unwrap_or(0.0))
                .collect();
            let window = through_device(&self.backend, &self.scratch, 0, &window)?;
            let computed: Vec<f32> = (0..tile)
                .map(|at| codec.output(self.step, &window, at))
                .collect();
            out.extend(through_device(
                &self.backend,
                &self.scratch,
                window.len() * size_of::<f32>(),
                &computed,
            )?);
        }
        Ok(out)
    }
}

#[test]
fn valid_port_decodes_and_encodes_the_same_in_every_tile_layout_the_device_has_room_for(
) -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("tiles", &[MIB]);
    let x: Vec<f32> = (0..(1 << 20) - 16)
        .map(|i| (i as f32 * 0.003).sin())
        .collect();
    let page = cpu(64 * MIB).vmm_granularity();
    for codec in [Codec::Decode, Codec::Encode] {
        let expected = expected_codec(&checkpoint.blocks[0], &x, codec);
        let layouts = TiledCodec::layouts(codec, x.len());
        // The smallest device grant each layout fits in, set once the kernel is loaded. Each is less than the layout
        // before it needs, so every tiling is the first that fits somewhere.
        let grants: Vec<usize> = layouts
            .iter()
            .map(|layout| layout.device_bytes.div_ceil(page) * page)
            .collect();
        assert!(
            grants.windows(2).all(|pair| pair[1] < pair[0]),
            "{grants:?}"
        );

        for (tiling, &grant_bytes) in grants.iter().enumerate() {
            let backend = cpu(64 * MIB);
            let mut port = TiledCodec::load(&backend, &checkpoint, "valid.tiles")?;
            backend.set_budget_bytes(grant_bytes);
            backend.reset_peak_stats();
            let out = port.run(codec, &x)?;
            assert_eq!(
                port.tiling_taken,
                Some(tiling),
                "{codec:?} with a device grant of {grant_bytes} bytes"
            );
            assert!(
                out == expected,
                "{codec:?} in {} tiles computed something else",
                TILINGS[tiling]
            );
            let scratch = port.scratch.mapped_bytes();
            let declared = layouts[tiling].device_bytes;
            assert!(
                (declared..declared + page).contains(&scratch),
                "{scratch} for {declared}"
            );
            assert_eq!(backend.peak_vram_bytes(), scratch);
        }

        // A port that ran in its smallest layout takes the largest again once the
        // device has the room, and one with room for no layout is refused.
        let (smallest, largest) = (grants[grants.len() - 1], grants[0]);
        let backend = cpu(64 * MIB);
        let mut port = TiledCodec::load(&backend, &checkpoint, "valid.tiles")?;
        backend.set_budget_bytes(smallest);
        assert!(port.run(codec, &x)? == expected);
        assert_eq!(port.tiling_taken, Some(TILINGS.len() - 1));
        backend.set_budget_bytes(largest);
        assert!(port.run(codec, &x)? == expected);
        assert_eq!(port.tiling_taken, Some(0));
        drop(port);

        let backend = cpu(64 * MIB);
        let mut port = TiledCodec::load(&backend, &checkpoint, "valid.tiles")?;
        backend.set_budget_bytes(smallest - page);
        let before = held(&backend);
        port.run(codec, &x)
            .expect_err("a pass ran in less device memory than its smallest tile needs");
        assert_eq!(held(&backend), before);
    }
    Ok(())
}

/// Values in one row of the state a generating port keeps for each token.
const STATE_ROW: usize = 1 << 16;
const STATE_ROW_BYTES: usize = STATE_ROW * size_of::<f32>();

/// The row token `t` adds, from the rows of every token before it.
fn next_state_row(steps: &[(f32, f32)], t: usize, earlier: &[f32]) -> Vec<f32> {
    let (scale, bias) = steps[t % steps.len()];
    earlier
        .iter()
        .enumerate()
        .map(|(j, sum)| scale * (sum / (t + 1) as f32) + bias + (j % 251) as f32 * 0.001)
        .collect()
}

/// The rows `tokens` tokens of generation add, without the runtime.
fn expected_generation(blocks: &[Vec<u8>], tokens: usize) -> Vec<Vec<f32>> {
    let steps: Vec<(f32, f32)> = blocks.iter().map(|block| block_step(block)).collect();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for t in 0..tokens {
        let mut earlier = vec![0f32; STATE_ROW];
        for row in &rows {
            for (sum, v) in earlier.iter_mut().zip(row) {
                *sum += v;
            }
        }
        rows.push(next_state_row(&steps, t, &earlier));
    }
    rows
}

/// A port that generates token by token and keeps a row of state on the device for each
/// token so far, which every later token reads.
struct Generator {
    backend: Arc<CudaBackend>,
    _weights: BlockStreamer,
    steps: Vec<(f32, f32)>,
    state: ManagedWorkspace,
    scratch: ManagedWorkspace,
    /// Rows of state written so far.
    rows: usize,
    /// Trips the backend's cancellation before the token of this index.
    cancel_before: Option<usize>,
}

impl Generator {
    fn load(backend: &Arc<CudaBackend>, checkpoint: &Checkpoint, key: &str) -> Result<Self> {
        let (weights, steps) = load_steps(backend, checkpoint, key)?;
        Ok(Self {
            backend: Arc::clone(backend),
            _weights: weights,
            steps,
            state: ManagedWorkspace::new(backend),
            scratch: ManagedWorkspace::new(backend),
            rows: 0,
            cancel_before: None,
        })
    }

    /// Generates `tokens` more tokens and returns the rows they added.
    fn generate(&mut self, tokens: usize) -> Result<Vec<Vec<f32>>> {
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();
        // The state holds a row for every token this call can reach, and the rows of the
        // calls before it move into it.
        let needed = (self.rows + tokens) * STATE_ROW_BYTES;
        if needed > self.state.mapped_bytes() {
            let grown = ManagedWorkspace::with_bytes(&backend, needed)?;
            if self.rows > 0 {
                unsafe {
                    dinkster_hal::d2d_copy_async(
                        grown.ptr_offset(0),
                        self.state.ptr_offset(0).cast_const(),
                        self.rows * STATE_ROW_BYTES,
                        stream,
                    )?;
                }
                backend.sync_compute()?;
            }
            self.state = grown;
        }
        self.scratch.fit(STATE_ROW_BYTES)?;
        let mut added = Vec::with_capacity(tokens);
        for _ in 0..tokens {
            let t = self.rows;
            if self.cancel_before == Some(t) {
                backend.trip_cancel();
            }
            backend.check_cancelled()?;
            let mut earlier = vec![0f32; STATE_ROW];
            let mut row = vec![0f32; STATE_ROW];
            for s in 0..t {
                self.state.copy_to_host_async(
                    s * STATE_ROW_BYTES,
                    bytemuck::cast_slice_mut(&mut row),
                    stream,
                )?;
                backend.sync_compute()?;
                for (sum, v) in earlier.iter_mut().zip(&row) {
                    *sum += v;
                }
            }
            let next = next_state_row(&self.steps, t, &earlier);
            self.scratch
                .copy_from_host_async(0, bytemuck::cast_slice(&next), stream)?;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    self.state.ptr_offset(t * STATE_ROW_BYTES),
                    self.scratch.ptr_offset(0).cast_const(),
                    STATE_ROW_BYTES,
                    stream,
                )?;
            }
            backend.sync_compute()?;
            self.rows += 1;
            self.state.copy_to_host_async(
                t * STATE_ROW_BYTES,
                bytemuck::cast_slice_mut(&mut row),
                stream,
            )?;
            backend.sync_compute()?;
            added.push(row);
        }
        Ok(added)
    }
}

#[test]
fn valid_port_with_growing_state_accounts_for_it_through_generation_and_cancellation() -> Result<()>
{
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("generate", &[MIB, MIB / 2]);
    let expected = expected_generation(&checkpoint.blocks, 24);
    let backend = cpu(64 * MIB);
    let before = held(&backend);
    let workspace = PoolUse::Workspace as usize;
    let unclassified = PoolUse::Unclassified as usize;

    // Every token in one call: the device holds a row for each token and one row of
    // scratch, each of them stated, and nothing else.
    let mut port = Generator::load(&backend, &checkpoint, "valid.generate")?;
    let loaded = held(&backend);
    backend.reset_peak_stats();
    assert!(port.generate(24)? == expected);
    let (state, scratch) = (port.state.mapped_bytes(), port.scratch.mapped_bytes());
    assert_eq!(state, 24 * STATE_ROW_BYTES);
    assert_eq!(scratch, STATE_ROW_BYTES);
    assert_eq!(backend.peak_vram_bytes(), state + scratch);
    let during = held(&backend);
    assert_eq!(
        during.device[workspace] - loaded.device[workspace],
        state + scratch
    );
    assert_eq!(during.device[unclassified], loaded.device[unclassified]);
    assert_eq!(during.host, loaded.host);
    drop(port);
    assert_eq!(held(&backend), before);

    // The same tokens over two calls: the state grows and keeps the rows it had.
    let mut port = Generator::load(&backend, &checkpoint, "valid.generate")?;
    let mut rows = port.generate(8)?;
    assert_eq!(port.state.mapped_bytes(), 8 * STATE_ROW_BYTES);
    rows.extend(port.generate(16)?);
    assert!(rows == expected, "state that grew between calls lost rows");
    assert_eq!(port.state.mapped_bytes(), 24 * STATE_ROW_BYTES);
    drop(port);

    // A device grant with no room for the state to grow: the call is refused, the rows
    // so far are intact, and generation goes on from them once there is room.
    let mut port = Generator::load(&backend, &checkpoint, "valid.generate")?;
    port.generate(8)?;
    backend.set_budget_bytes(backend.allocated_vram_bytes() + 8 * STATE_ROW_BYTES);
    let starved = held(&backend);
    port.generate(16)
        .expect_err("state grew past the device grant");
    assert_eq!(held(&backend), starved, "a refused call left memory behind");
    assert_eq!(port.rows, 8);
    backend.set_budget_bytes(64 * MIB);
    assert!(port.generate(16)? == expected[8..]);
    drop(port);

    // Cancelled before its sixth token: the five rows written stay accounted for, the
    // next call goes on from them, and unloading leaves nothing.
    let mut port = Generator::load(&backend, &checkpoint, "valid.generate")?;
    port.cancel_before = Some(5);
    let error = port
        .generate(24)
        .expect_err("a cancelled call returned a result");
    assert!(
        format!("{error:#}").to_lowercase().contains("cancel"),
        "{error:#}"
    );
    backend.clear_cancel();
    assert_eq!(port.rows, 5);
    let cancelled = held(&backend);
    assert_eq!(
        cancelled.device[workspace] - loaded.device[workspace],
        port.state.mapped_bytes() + port.scratch.mapped_bytes()
    );
    assert_eq!(cancelled.device[unclassified], loaded.device[unclassified]);
    port.cancel_before = None;
    assert!(port.generate(19)? == expected[5..]);
    drop(port);
    assert_eq!(held(&backend), before);
    Ok(())
}

/// Values in one row of each stream of a port with a video and an audio stream.
const STREAM_ROW: [usize; 2] = [1 << 16, 1 << 12];

/// The row stream `stream` needs at step `i`.
fn stream_row((scale, bias): (f32, f32), stream: usize, i: usize) -> Vec<f32> {
    (0..STREAM_ROW[stream])
        .map(|j| scale * (j as f32 * 0.001 + (i + 3 * stream) as f32).sin() + bias)
        .collect()
}

/// What one step adds to the output: its video row joined with its audio row.
fn joined(video: &[f32], audio: &[f32]) -> Vec<f32> {
    video
        .iter()
        .enumerate()
        .map(|(j, v)| v + 0.5 * audio[j % audio.len()])
        .collect()
}

/// What `steps` steps compute, without the runtime.
fn expected_streams(blocks: &[Vec<u8>], steps: usize) -> Vec<f32> {
    let mut out = vec![0f32; STREAM_ROW[0]];
    for i in 0..steps {
        let video = stream_row(block_step(&blocks[0]), 0, i);
        let audio = stream_row(block_step(&blocks[1]), 1, i);
        for (sum, v) in out.iter_mut().zip(joined(&video, &audio)) {
            *sum += v;
        }
    }
    out
}

/// A port with a video and an audio stream. Each step needs a row of each, which is the
/// same in every call and worth keeping between calls when the host has the room.
struct AudioVideo {
    backend: Arc<CudaBackend>,
    _weights: BlockStreamer,
    steps: Vec<(f32, f32)>,
    scratch: ManagedWorkspace,
    rows: Box<dyn managed::RowStore>,
    /// Rows worked out, as against taken from the store.
    computed: usize,
}

impl AudioVideo {
    fn row(&mut self, stream: usize, i: usize) -> Result<Vec<f32>> {
        let key = (stream as u64) << 32 | i as u64;
        if let Some(row) = self.rows.get(key)? {
            return Ok(row);
        }
        self.computed += 1;
        let row = stream_row(self.steps[stream], stream, i);
        self.rows.offer(key, &row)?;
        Ok(row)
    }

    fn run(&mut self, steps: usize) -> Result<Vec<f32>> {
        self.scratch.fit(STREAM_ROW[0] * size_of::<f32>())?;
        let mut out = vec![0f32; STREAM_ROW[0]];
        for i in 0..steps {
            self.backend.check_cancelled()?;
            let (video, audio) = (self.row(0, i)?, self.row(1, i)?);
            let step = through_device(&self.backend, &self.scratch, 0, &joined(&video, &audio))?;
            for (sum, v) in out.iter_mut().zip(step) {
                *sum += v;
            }
        }
        Ok(out)
    }
}

/// Gives the host room for a stated number of bytes of copies nothing needs, beside what
/// it holds and what running work was admitted for, and puts the pool's settings back
/// when dropped.
struct OptionalRoom {
    cap: Option<usize>,
    high_ram: bool,
}

impl OptionalRoom {
    fn of(bytes: usize) -> Self {
        let pool = HostRamPool::global();
        let was = Self {
            cap: pool.explicit_cap_bytes(),
            high_ram: pool.high_ram(),
        };
        pool.set_high_ram(true);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + pool.required_bytes() + bytes));
        was
    }
}

impl Drop for OptionalRoom {
    fn drop(&mut self) {
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(self.cap);
        pool.set_high_ram(self.high_ram);
    }
}

#[test]
fn valid_port_with_row_caches_keeps_rows_only_in_optional_room_and_runs_the_same_without_it(
) -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    const STEPS: usize = 6;
    let checkpoint = Checkpoint::write("streams", &[MIB, MIB / 2]);
    let expected = expected_streams(&checkpoint.blocks, STEPS);
    let all_rows = STEPS * (STREAM_ROW[0] + STREAM_ROW[1]) * size_of::<f32>();
    let backend = cpu(64 * MIB);
    let pool = HostRamPool::global();
    let before = held(&backend);

    // Room for every row twice over, for half of them, and for none.
    for room in [2 * all_rows, all_rows / 2, 0] {
        let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
        let (weights, steps) = load_steps(&backend, &checkpoint, "valid.streams")?;
        let rows = managed::row_store(&backend, &grant, &checkpoint.path).expect(
            "the runtime has no store for rows a port may keep between calls, so a port \
             with audio and video row caches decides for itself what stays on the host",
        );
        let mut port = AudioVideo {
            backend: Arc::clone(&backend),
            _weights: weights,
            steps,
            scratch: ManagedWorkspace::new(&backend),
            rows,
            computed: 0,
        };
        let loaded = held(&backend);
        let optional = OptionalRoom::of(room);
        backend.reset_peak_stats();

        // The result is the same whatever was kept, in the first call and the second.
        assert!(port.run(STEPS)? == expected, "with room for {room} bytes");
        assert_eq!(port.computed, 2 * STEPS);
        let kept = port.rows.retained_bytes();
        assert!(port.run(STEPS)? == expected, "with room for {room} bytes");

        // What was kept is what the host pool sees beyond the weights. It fits the room
        // there was, it is not counted as memory the call needs, and it is apart from
        // the pass's scratch on the device.
        let during = held(&backend);
        assert_eq!(during.host - loaded.host, port.rows.retained_bytes());
        assert!(kept <= room, "{kept} bytes kept in room for {room}");
        assert_eq!(during.host_required, loaded.host_required);
        assert_eq!(backend.peak_vram_bytes(), port.scratch.mapped_bytes());
        if room >= all_rows {
            // Every row was kept and none was worked out twice.
            assert!(kept >= all_rows, "{kept} of {all_rows} bytes kept");
            assert_eq!(port.computed, 2 * STEPS);
        }
        if room == 0 {
            // Nothing was kept, and the call ran all the same.
            assert_eq!(kept, 0);
            assert_eq!(port.computed, 4 * STEPS);
            assert_eq!(pool.stats().held_host_bytes, loaded.host);
        }

        drop(optional);
        drop(port);
        grant.end();
        assert_eq!(held(&backend), before, "after room for {room} bytes");
    }
    Ok(())
}

#[test]
fn valid_port_runs_in_its_next_layout_when_the_device_refuses_the_widest() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("fallback", &[MIB]);
    let x: Vec<f32> = (0..(1 << 20) - 16)
        .map(|i| (i as f32 * 0.003).sin())
        .collect();
    let codec = Codec::Decode;
    let expected = expected_codec(&checkpoint.blocks[0], &x, codec);
    let layouts = TiledCodec::layouts(codec, x.len());
    let backend = cpu(64 * MIB);
    let page = backend.vmm_granularity();
    let pages = |bytes: usize| bytes.div_ceil(page) * page;
    let (widest, next) = (layouts[0].device_bytes, layouts[1].device_bytes);
    let empty = held(&backend);
    let mut port = TiledCodec::load(&backend, &checkpoint, "valid.fallback")?;

    // Other work is running on the device, with scratch of its own. The pool counts
    // that scratch as memory that could give way, and it gives none while its work
    // runs. The budget has room beside it for the second layout and not for the widest.
    let running = ManagedWorkspace::with_bytes(&backend, pages(widest))?;
    backend.set_budget_bytes(backend.allocated_vram_bytes() + pages(next));
    assert!(
        port.scratch.could_fit(widest),
        "the pool rules the widest layout out by arithmetic, so the device is never asked"
    );
    let refusals = backend.pool().stats().refused;

    // The widest layout is asked of the device, which has no room, and the pass runs in
    // the next one. That is not a refused request: the work had a layout left.
    let out = port.run(codec, &x)?;
    assert_eq!(port.tiling_taken, Some(1));
    assert!(
        out == expected,
        "the pass computed something else in its second layout"
    );
    assert!((next..next + page).contains(&port.scratch.mapped_bytes()));
    assert_eq!(
        backend.allocated_vram_bytes(),
        running.mapped_bytes() + port.scratch.mapped_bytes(),
        "something of the layout that was given up is still held"
    );
    assert_eq!(backend.pool().stats().refused, refusals);

    // The same port, once the other work is done, takes its widest layout again.
    drop(running);
    backend.set_budget_bytes(pages(widest));
    assert!(port.run(codec, &x)? == expected);
    assert_eq!(port.tiling_taken, Some(0));
    drop(port);
    assert_eq!(held(&backend), empty);
    Ok(())
}

const GIB: usize = 1 << 30;

fn workload(requested: MultiGpuDiffusionMode, heads: usize) -> managed::Workload {
    managed::Workload {
        requested,
        heads,
        controlled: false,
        cfg: 1.0,
        rank_bytes: GIB,
    }
}

#[test]
fn selection_follows_the_workload_and_the_devices_whatever_the_family() -> Result<()> {
    use MultiGpuDiffusionMode::{Auto, Ring, Sequence};
    let linked = |_: usize, _: usize| true;
    let ring = Ring { fp8: false };

    // A sequence split divides heads evenly, so it takes the most devices that divide
    // them, up to the eight a group can hold. Two workloads that differ in nothing but
    // their heads, as two families do, get what their heads allow.
    for (heads, by_count) in [
        (24, [1, 2, 3, 4, 4, 6, 6, 8, 8]),
        (16, [1, 2, 2, 4, 4, 4, 4, 8, 8]),
    ] {
        for (devices, ranks) in (1..).zip(by_count) {
            let chosen =
                managed::select(&workload(Sequence, heads), &vec![8 * GIB; devices], linked)?;
            assert_eq!(
                (chosen.mode, chosen.ranks),
                (if devices == 1 { Auto } else { Sequence }, ranks),
                "{heads} heads on {devices} devices"
            );
        }
    }
    // A ring splits tokens, so it takes every device whatever the heads.
    for (devices, ranks) in (1..).zip([1, 2, 3, 4, 5, 6, 7, 8, 8]) {
        let chosen = managed::select(&workload(ring, 16), &vec![8 * GIB; devices], linked)?;
        assert_eq!(
            (chosen.mode, chosen.ranks),
            (if devices == 1 { Auto } else { ring }, ranks),
            "a ring on {devices} devices"
        );
    }

    // A sequence split stops at the first device that lacks a direct link with one
    // before it, in either direction.
    let four = [8 * GIB; 4];
    for unlinked in [(2, 0), (0, 2), (1, 2)] {
        let access = |a: usize, b: usize| (a, b) != unlinked;
        let chosen = managed::select(&workload(Sequence, 24), &four, access)?;
        assert_eq!(
            (chosen.mode, chosen.ranks),
            (Sequence, 2),
            "without {unlinked:?}"
        );
    }
    // With no link to the first device there is no split, and guidance takes a second
    // device when there is guidance to split.
    let access = |a: usize, b: usize| a.min(b) != 0 || a == b;
    let plain = managed::select(&workload(Sequence, 24), &four, access)?;
    assert_eq!((plain.mode, plain.ranks), (Auto, 1));
    let guided = managed::Workload {
        cfg: 4.0,
        ..workload(Sequence, 24)
    };
    let chosen = managed::select(&guided, &four, access)?;
    assert_eq!((chosen.mode, chosen.ranks), (Auto, 2));
    // Controls rule a sequence split out, and guidance still takes its second device.
    let controlled = managed::Workload {
        controlled: true,
        ..guided
    };
    let chosen = managed::select(&controlled, &four, linked)?;
    assert_eq!((chosen.mode, chosen.ranks), (Auto, 2));
    Ok(())
}

#[test]
fn selection_that_gives_less_than_was_asked_or_offered_says_why() -> Result<()> {
    use MultiGpuDiffusionMode::Sequence;
    let linked = |_: usize, _: usize| true;
    let guided = managed::Workload {
        cfg: 4.0,
        ..workload(Sequence, 24)
    };
    let three = [8 * GIB; 3];
    let cases: [(&str, managed::Selection); 5] = [
        (
            "16 heads do not divide among 3 devices",
            managed::select(&workload(Sequence, 16), &three, linked)?,
        ),
        (
            "the third device has no direct link with the first",
            managed::select(&workload(Sequence, 24), &three, |a, b| (a, b) != (2, 0))?,
        ),
        (
            "controls rule out the sequence split that was asked for",
            managed::select(
                &managed::Workload {
                    controlled: true,
                    ..workload(Sequence, 24)
                },
                &three,
                linked,
            )?,
        ),
        (
            "guidance splits two ways and 3 devices were offered",
            managed::select(
                &managed::Workload {
                    requested: MultiGpuDiffusionMode::Auto,
                    ..guided
                },
                &three,
                linked,
            )?,
        ),
        (
            "nothing to split without guidance on 3 devices",
            managed::select(&workload(MultiGpuDiffusionMode::Auto, 24), &three, linked)?,
        ),
    ];
    // Each of these ran on fewer devices than it was offered: on that many of the three,
    // each once. Which of three devices granted alike is the runtime's to choose.
    for ((why, chosen), ranks) in cases.iter().zip([2, 2, 1, 2, 1]) {
        let mut devices = chosen.devices.clone();
        devices.sort_unstable();
        devices.dedup();
        assert!(
            devices.len() == ranks && chosen.ranks == ranks && devices.iter().all(|&d| d < 3),
            "{why}: ran on devices {:?}",
            chosen.devices
        );
    }
    // The two that split a sequence are a pair with a direct link in both directions.
    let unlinked = &cases[1].1.devices;
    assert!(
        !(unlinked.contains(&0) && unlinked.contains(&2)),
        "a sequence was split between devices {unlinked:?}, and device 2 does not read device 0"
    );
    let silent: Vec<&str> = cases
        .iter()
        .filter(|(_, chosen)| chosen.reason.is_none())
        .map(|(why, _)| *why)
        .collect();
    assert!(
        silent.is_empty(),
        "the runtime chose fewer devices and gave no reason when: {silent:#?}"
    );
    // Different causes are told apart.
    let mut reasons: Vec<&str> = cases
        .iter()
        .filter_map(|(_, chosen)| chosen.reason.as_deref())
        .collect();
    reasons.sort_unstable();
    reasons.dedup();
    assert_eq!(reasons.len(), cases.len(), "{reasons:#?}");
    Ok(())
}

#[test]
fn selection_does_not_count_a_device_too_small_for_a_rank() -> Result<()> {
    let linked = |_: usize, _: usize| true;
    let guided = managed::Workload {
        cfg: 4.0,
        ..workload(MultiGpuDiffusionMode::Auto, 24)
    };
    // Two devices with room for a rank each: both are used.
    let even = managed::select(&guided, &[8 * GIB, 8 * GIB], linked)?;
    assert_eq!(even.devices, [0, 1]);
    // One device cannot hold the smallest layout of a rank. The call runs on the other
    // alone, wherever that one stands in the offer, and says why, or is refused; no rank
    // is given a device it cannot load on.
    for budgets in [[8 * GIB, GIB / 4], [GIB / 4, 8 * GIB]] {
        let fits = budgets.iter().position(|&bytes| bytes == 8 * GIB).unwrap();
        match managed::select(&guided, &budgets, linked) {
            Err(_) => {}
            Ok(uneven) => {
                assert_eq!(
                    uneven.devices,
                    [fits],
                    "offered {budgets:?} bytes: a rank of {GIB} bytes was placed on a device \
                     with a budget of {} bytes",
                    GIB / 4
                );
                assert_eq!(uneven.ranks, 1);
                assert!(uneven.reason.is_some());
            }
        }
    }
    Ok(())
}

#[test]
fn selection_runs_a_whole_rank_only_where_it_fits_whichever_device_is_offered_first() -> Result<()>
{
    let linked = |_: usize, _: usize| true;
    // Guidance on two devices runs a whole copy of the model on each.
    let guided = managed::Workload {
        cfg: 4.0,
        rank_bytes: 20 * GIB,
        ..workload(MultiGpuDiffusionMode::Auto, 24)
    };
    // Both devices hold a copy, in either order: both run one.
    for budgets in [[40 * GIB, 20 * GIB], [20 * GIB, 40 * GIB]] {
        let both = managed::select(&guided, &budgets, linked)?;
        assert_eq!(both.devices, [0, 1], "budgets {budgets:?}");
        assert!(both.reason.is_none(), "{:?}", both.reason);
    }
    // One device holds a copy and the other does not. The call runs on the one that
    // does, wherever it stands in the offer, and says why the other is left out.
    let mut wrong = Vec::new();
    for budgets in [[40 * GIB, 10 * GIB], [10 * GIB, 40 * GIB]] {
        let fits = budgets.iter().position(|&bytes| bytes == 40 * GIB).unwrap();
        let order = budgets.map(|bytes| bytes / GIB);
        match managed::select(&guided, &budgets, linked) {
            Ok(chosen) if chosen.devices != [fits] => wrong.push(format!(
                "offered {order:?} GiB for ranks of 20 GiB: ran on devices {:?}, not on {:?}",
                chosen.devices,
                [fits]
            )),
            Ok(chosen) if chosen.reason.is_none() => wrong.push(format!(
                "offered {order:?} GiB for ranks of 20 GiB: left a device out and gave no reason"
            )),
            Ok(_) => {}
            Err(refused) => wrong.push(format!(
                "offered {order:?} GiB for ranks of 20 GiB: refused a call that device {fits} \
                 runs alone: {refused}"
            )),
        }
    }
    // No device holds a copy. The model then runs as it does on a device too small for
    // it, its weights read in a block at a time, and the call is not refused. The
    // devices it runs on are the same whichever is offered first.
    let mut streamed = Vec::new();
    for budgets in [[12 * GIB, 10 * GIB], [10 * GIB, 12 * GIB]] {
        let order = budgets.map(|bytes| bytes / GIB);
        match managed::select(&guided, &budgets, linked) {
            Ok(chosen) => {
                let mut devices = chosen.devices.clone();
                devices.sort_unstable();
                devices.dedup();
                if devices.is_empty()
                    || devices.len() != chosen.devices.len()
                    || devices.iter().any(|&device| device >= budgets.len())
                {
                    wrong.push(format!(
                        "offered {order:?} GiB for ranks of 20 GiB: ran on devices {:?}",
                        chosen.devices
                    ));
                }
                // The devices by what they were granted, which names them in either order.
                let mut granted: Vec<usize> = devices.iter().map(|&device| order[device]).collect();
                granted.sort_unstable();
                streamed.push(granted);
            }
            Err(refused) => wrong.push(format!(
                "offered {order:?} GiB for ranks of 20 GiB: refused a call that runs with its \
                 weights read in as it goes: {refused}"
            )),
        }
    }
    if let [first, second] = &streamed[..] {
        if first != second {
            wrong.push(format!(
                "ranks of 20 GiB ran on the devices granted {first:?} GiB when the 12 GiB \
                 device was offered first and on {second:?} GiB when it was offered second"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}

#[test]
fn selection_names_an_owner_for_what_every_rank_holds() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let base = Checkpoint::write("ranks-base", &UNEVEN);
    let adapter = Checkpoint::write("ranks-adapter", &[MIB / 4; 5]);
    let (first, second) = (cpu(64 * MIB), cpu(64 * MIB));
    let host = HostRamPool::global();
    let before = host.stats().held_host_bytes;
    let grant = managed::admit(&first, base.weight_bytes() + adapter.weight_bytes());

    // Two ranks on the same weights. The second also holds weights the first does not.
    let rank0 = SyntheticPort::load(&first, &base, "valid.ranks", &[], Fault::None)?;
    let shared = host.stats().held_host_bytes - before;
    let rank1 = SyntheticPort::load(&second, &base, "valid.ranks", &[], Fault::None)?
        .with_adapter(&adapter, "valid.ranks-adapter")?;
    let held_by_group = host.stats().held_host_bytes - before;
    assert!(held_by_group > shared);

    // The shared weights are held once and both ranks name the same owner for them.
    let both: Vec<_> = rank0.owners().into_iter().chain(rank1.owners()).collect();
    assert_eq!(owned_once(&both), held_by_group);
    // A second rank on the same weights and nothing else holds no host bytes of its own,
    // and names the owners the first rank names.
    let replica = SyntheticPort::load(&second, &base, "valid.ranks", &[], Fault::None)?;
    assert_eq!(host.stats().held_host_bytes - before, held_by_group);
    let replicas: Vec<_> = rank0.owners().into_iter().chain(replica.owners()).collect();
    assert_eq!(owned_once(&replicas), shared);
    drop(replica);
    // Which of these owners the runtime lists for a group, and that it refuses a group
    // with a rank that holds weights rank zero does not, is checked on the engine itself
    // in `unified/multigpu/tests.rs`: the runtime builds a group only inside its engine.
    drop(grant);
    Ok(())
}

/// Bytes at the start of each block of an `OperationPort` that belong to no operation.
const HEAD: usize = 4096;

/// A port whose blocks are each a head and several operations of uneven size. It says at
/// load where each operation's weights are, and before it reads one, that it is about to.
/// Where the weights are when it does is the runtime's business.
struct OperationPort {
    streamer: BlockStreamer,
    /// Offset and length of each operation in each block.
    operations: Vec<Vec<(usize, usize)>>,
    block_bytes: Vec<usize>,
    scratch: ManagedWorkspace,
}

impl OperationPort {
    /// The block sizes of a checkpoint whose blocks hold operations of `operation_bytes`.
    fn block_bytes(operation_bytes: &[&[usize]]) -> Vec<usize> {
        operation_bytes
            .iter()
            .map(|operations| HEAD + operations.iter().sum::<usize>())
            .collect()
    }

    fn load(
        backend: &Arc<CudaBackend>,
        checkpoint: &Checkpoint,
        key: &str,
        operation_bytes: &[&[usize]],
    ) -> Result<Self> {
        let block_bytes = Self::block_bytes(operation_bytes);
        let lens: Vec<Vec<usize>> = operation_bytes.iter().map(|o| o.to_vec()).collect();
        let (operations, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &checkpoint.path,
            key,
            &block_bytes,
            0,
            move |archive, i, sink| {
                let bytes = archive.bytes(&format!("blk.{i}.raw"))?;
                sink.push_aligned(&bytes[..HEAD]);
                let mut from = HEAD;
                let mut placed = Vec::new();
                for &len in &lens[i] {
                    let at = sink.push_aligned(&bytes[from..from + len]);
                    sink.note_op(at, at + len);
                    // The block reads back as it was written only if nothing was moved.
                    ensure!(at == from, "operation packed at {at}, written at {from}");
                    placed.push((at, len));
                    from += len;
                }
                Ok(placed)
            },
        )?;
        Ok(Self {
            streamer,
            operations,
            block_bytes,
            scratch: ManagedWorkspace::new(backend),
        })
    }

    /// Device bytes of scratch a pass over `elements` values needs: the largest operation
    /// and one activation.
    fn scratch_bytes(&self, elements: usize) -> usize {
        let largest = self
            .operations
            .iter()
            .flatten()
            .map(|&(_, len)| len)
            .max()
            .unwrap_or(0);
        largest.max(HEAD) + elements * size_of::<f32>()
    }

    fn forward(&mut self, x: &[f32], time: f32) -> Result<Vec<f32>> {
        let activation = self.scratch_bytes(x.len()) - x.len() * size_of::<f32>();
        self.scratch.fit(self.scratch_bytes(x.len()))?;
        let mut x = x.to_vec();
        let mut read = vec![0u8; self.block_bytes.iter().copied().max().unwrap_or(0)];
        let (scratch, operations, lens) = (&self.scratch, &self.operations, &self.block_bytes);
        self.streamer.run_all(None, |i, block, backend| {
            backend.check_cancelled()?;
            let stream = backend.compute_stream();
            let mut fetch = |at: usize, len: usize, announced: bool| -> Result<()> {
                let from = unsafe { block.cast::<u8>().add(at) }.cast::<c_void>();
                if announced {
                    dinkster_nn::weights_in_use(from, stream)?;
                }
                unsafe {
                    dinkster_hal::d2d_copy_async(scratch.ptr_offset(0), from, len, stream)?;
                }
                scratch.copy_to_host_async(0, &mut read[at..at + len], stream)?;
                backend.sync_compute()
            };
            fetch(0, HEAD, false)?;
            for &(at, len) in &operations[i] {
                fetch(at, len, true)?;
            }
            let (scale, bias) = block_step(&read[..lens[i]]);
            for v in &mut x {
                *v = *v * scale + bias * time;
            }
            x = through_device(backend, scratch, activation, &x)?;
            Ok(())
        })?;
        Ok(x)
    }
}

/// On a device that maps weights page by page, the same port computes the same result
/// with its weights whole on the device, streamed a block at a time and streamed an
/// operation at a time, and a grant too small for its largest operation is refused. The
/// CPU device reads weights in place from host memory and has no placement to vary, so
/// there is nothing to run on a build or a host without a paging device.
#[test]
fn valid_port_computes_the_same_wherever_the_device_places_its_weights() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return Ok(());
    }
    let backend = CudaBackend::new(8 << 30)?;
    if !backend.pool().maps_pages(&backend) {
        return Ok(());
    }
    let operation_bytes: [&[usize]; 4] = [
        &[24 * MIB, 10 * MIB, 40 * MIB, 16 * MIB],
        &[40 * MIB],
        &[10 * MIB, 16 * MIB],
        &[24 * MIB, 40 * MIB, 16 * MIB, 10 * MIB, 10 * MIB],
    ];
    let block_bytes = OperationPort::block_bytes(&operation_bytes);
    let checkpoint = Checkpoint::write("placed", &block_bytes);
    let x = latent();
    let expected = expected_forward(&checkpoint.blocks, &[], &x, 0.75);
    let base = backend.allocated_vram_bytes();
    let before = held(&backend);
    let mut grant = managed::admit(&backend, checkpoint.weight_bytes());
    let mut port = OperationPort::load(&backend, &checkpoint, "valid.placed", &operation_bytes)?;
    let scratch = port.scratch_bytes(x.len());
    let blocks = block_bytes.len();
    let largest_block = block_bytes.iter().copied().max().unwrap();

    // Device grants beyond what the backend held when it opened: room for every block,
    // for two of the largest, and for less than the largest block but more than the
    // largest operation.
    let mut seen = Vec::new();
    for (weights, placed) in [
        (checkpoint.weight_bytes() + 64 * MIB, "whole on the device"),
        (2 * largest_block + 32 * MIB, "a block at a time"),
        (60 * MIB, "an operation at a time"),
    ] {
        port.streamer.park_to_pinned_host()?;
        port.scratch.release()?;
        let grant_bytes = base + weights + scratch + blocks * backend.vmm_granularity();
        backend.set_budget_bytes(grant_bytes);
        let out = port.forward(&x, 0.75)?;
        assert!(out == expected, "weights {placed} computed something else");
        let placement = port.streamer.placement();
        let kind = match (placement.resident_blocks == blocks, placement.by_operation) {
            (true, false) => "whole on the device",
            (false, false) => "a block at a time",
            (_, true) => "an operation at a time",
        };
        assert_eq!(
            kind, placed,
            "{placement:?} in a grant of {weights} bytes for weights"
        );
        assert!(
            backend.allocated_vram_bytes() <= grant_bytes,
            "{} bytes held in a grant of {grant_bytes}",
            backend.allocated_vram_bytes()
        );
        seen.push(placement);
    }
    assert!(seen[0] != seen[1] && seen[1] != seen[2]);

    // Less than the largest operation: refused, with the weights and the pools as they
    // were, and the port runs again once there is room.
    port.streamer.park_to_pinned_host()?;
    port.scratch.release()?;
    let parked = held(&backend);
    backend.set_budget_bytes(base + 8 * MIB);
    port.forward(&x, 0.75)
        .expect_err("a pass ran in less device memory than its largest operation needs");
    assert_eq!(held(&backend), parked, "a refused pass left memory behind");
    backend.set_budget_bytes(base + checkpoint.weight_bytes() + scratch + 64 * MIB);
    assert!(port.forward(&x, 0.75)? == expected);

    drop(port);
    grant.end();
    let after = held(&backend);
    assert_eq!(
        (after.host, after.host_required),
        (before.host, before.host_required)
    );
    assert_eq!(
        after.device[PoolUse::Unclassified as usize],
        before.device[PoolUse::Unclassified as usize]
    );
    Ok(())
}

/// A valid port of uneven blocks from `checkpoint`.
fn plain_port(
    backend: &Arc<CudaBackend>,
    checkpoint: &Checkpoint,
    key: &str,
) -> Result<Box<dyn DiffusionModel>> {
    boxed(SyntheticPort::load(
        backend,
        checkpoint,
        key,
        &[],
        Fault::None,
    )?)
}

/// How long a step that must not wait is given before it is taken to be stuck.
const STUCK: std::time::Duration = std::time::Duration::from_secs(20);

/// A call may end its own invocation from a callback it makes, such as a progress
/// callback that stops the work: the close cannot wait for the call it is made in. The
/// grant starts nothing from that moment, the call goes on covered as a call that was
/// already running is, with its device, and gives the result it would have given; the
/// device is the grant's no longer once the call has returned. A close from another
/// thread is not the call's own and still waits for the call to return. The port is
/// not lost with either grant: a later call that names its checkpoint runs it.
///
/// The call that closes its own grant runs on a thread of its own with a time limit, so
/// a close that waits for its own call fails this test and does not hang it.
#[test]
fn a_call_ends_its_own_grant_from_inside_and_another_thread_waits_for_the_call() -> Result<()> {
    use std::sync::mpsc::{channel, RecvTimeoutError};
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("closes-itself", &UNEVEN);
    let backend = cpu(128 * MIB);
    let before = held(&backend);
    let x = latent();

    let mut first = managed::admit_weights(&backend, &[&checkpoint.path]);
    let mut port = managed::load_kept(&first, &checkpoint.path, || {
        plain_port(&backend, &checkpoint, "valid.closes-itself")
    })?;
    let expected = managed::sample_kept(&first, &mut port, &x, SHAPE, &SIGMAS)?;
    first.end();
    assert!(!backend.has_live_grant());

    // From inside the call, on the call's own thread.
    let grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    let (done, returned) = channel();
    let (device, input) = (Arc::clone(&backend), x.clone());
    std::thread::spawn(move || {
        let remote = grant.remote();
        let mut seen = None;
        let sampled =
            managed::sample_kept_around(&grant, &mut port, &input, SHAPE, &SIGMAS, || {
                remote.close();
                seen = Some((remote.starts_nothing(), device.has_live_grant()));
            });
        let after = (remote.starts_nothing(), device.has_live_grant());
        let _ = done.send((port, grant, sampled, seen, after));
    });
    let (mut port, mut grant, sampled, seen, after) = match returned.recv_timeout(STUCK) {
        Ok(all) => all,
        Err(_) => panic!(
            "a call that closed its own grant from inside had not returned after {STUCK:?}: \
             the close waits for the call it was made in"
        ),
    };
    let sampled = sampled?;
    assert!(
        sampled[0] == expected && sampled[1] == expected,
        "the call that closed its own grant sampled otherwise"
    );
    assert_eq!(
        seen,
        Some((true, true)),
        "inside the call, after its close: whether the grant starts nothing, and whether \
         the call still has its device"
    );
    assert_eq!(
        after,
        (true, false),
        "once the call returned: whether the grant starts nothing, and whether the device \
         is still the grant's"
    );
    managed::sample_kept(&grant, &mut port, &x, SHAPE, &SIGMAS)
        .expect_err("a call ran under the grant its own call had closed");
    grant.end();

    // From another thread, while a call of the grant is in its callback.
    let grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    let remote = grant.remote();
    let (entered, is_inside) = channel();
    let (leave, may_leave) = channel::<()>();
    let (done, returned) = channel();
    let input = x.clone();
    let call = std::thread::spawn(move || {
        let sampled =
            managed::sample_kept_around(&grant, &mut port, &input, SHAPE, &SIGMAS, || {
                let _ = entered.send(());
                let _ = may_leave.recv_timeout(STUCK);
            });
        let _ = done.send((port, grant, sampled));
    });
    is_inside
        .recv_timeout(STUCK)
        .expect("the call reached its callback");
    let (closed, close_returned) = channel();
    let closer = std::thread::spawn(move || {
        remote.close();
        let _ = closed.send(remote.starts_nothing());
    });
    let waited = close_returned.recv_timeout(std::time::Duration::from_millis(300));
    let still_granted = backend.has_live_grant();
    leave.send(()).unwrap();
    let (mut port, mut grant, sampled) = returned
        .recv_timeout(STUCK)
        .expect("the call returned once its callback did");
    let closed = close_returned.recv_timeout(STUCK);
    call.join().unwrap();
    closer.join().unwrap();
    assert_eq!(
        waited,
        Err(RecvTimeoutError::Timeout),
        "another thread's close returned while a call of the grant was still running"
    );
    assert!(still_granted, "the device was taken from a running call");
    let sampled = sampled?;
    assert!(
        sampled[0] == expected && sampled[1] == expected,
        "the call another thread closed the grant of sampled otherwise"
    );
    assert_eq!(closed, Ok(true), "the close did not return with the call");
    assert!(!backend.has_live_grant());
    grant.end();

    // The port outlives both grants.
    let mut later = managed::admit_weights(&backend, &[&checkpoint.path]);
    assert!(managed::sample_kept(&later, &mut port, &x, SHAPE, &SIGMAS)? == expected);
    later.end();
    drop(port);
    assert_eq!(held(&backend), before);
    Ok(())
}

/// A grant its own call has closed is still a grant a call is running under. Another
/// thread that closes it then, as an application ends an invocation it thinks is over,
/// is told so only when the call has returned and the device is released: its close
/// waits for the call, although the grant was closed before it asked, and does not
/// wait for ever. The call is not disturbed by either close.
#[test]
fn another_threads_close_of_a_grant_its_own_call_closed_waits_for_that_call() -> Result<()> {
    use std::sync::mpsc::{channel, RecvTimeoutError};
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("closed-twice", &UNEVEN);
    let backend = cpu(128 * MIB);
    let before = held(&backend);
    let x = latent();

    let mut first = managed::admit_weights(&backend, &[&checkpoint.path]);
    let mut port = managed::load_kept(&first, &checkpoint.path, || {
        plain_port(&backend, &checkpoint, "valid.closed-twice")
    })?;
    let expected = managed::sample_kept(&first, &mut port, &x, SHAPE, &SIGMAS)?;
    first.end();

    // The call closes its own grant in its callback and stays in the callback.
    let grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    let (inner, outer) = (grant.remote(), grant.remote());
    let (entered, is_inside) = channel();
    let (leave, may_leave) = channel::<()>();
    let (done, returned) = channel();
    let input = x.clone();
    let call = std::thread::spawn(move || {
        let sampled =
            managed::sample_kept_around(&grant, &mut port, &input, SHAPE, &SIGMAS, || {
                inner.close();
                let _ = entered.send(inner.starts_nothing());
                let _ = may_leave.recv_timeout(STUCK);
            });
        let _ = done.send((port, grant, sampled));
    });
    let closed_inside = match is_inside.recv_timeout(STUCK) {
        Ok(starts_nothing) => starts_nothing,
        Err(_) => panic!(
            "a call that closed its own grant from inside had not gone on after {STUCK:?}: \
             the close waits for the call it was made in"
        ),
    };

    // Another thread closes the same grant while the call is still in its callback.
    let (closed, close_returned) = channel();
    let device = Arc::clone(&backend);
    let closer = std::thread::spawn(move || {
        outer.close();
        let _ = closed.send(device.has_live_grant());
    });
    let waited = close_returned.recv_timeout(std::time::Duration::from_millis(300));
    let still_granted = backend.has_live_grant();
    leave.send(()).unwrap();
    let (mut port, mut grant, sampled) = returned
        .recv_timeout(STUCK)
        .expect("the call returned once its callback did");
    call.join().unwrap();
    let after = match waited {
        Err(RecvTimeoutError::Timeout) => close_returned.recv_timeout(STUCK),
        early => early,
    };

    let mut wrong = Vec::new();
    if !closed_inside {
        wrong.push("the grant still started calls after its own call closed it".to_string());
    }
    match waited {
        Err(RecvTimeoutError::Timeout) => {}
        Ok(granted) => wrong.push(format!(
            "another thread's close of a grant its own call had closed returned while \
             that call was still running, with the device {} the grant's",
            if granted { "still" } else { "no longer" }
        )),
        Err(RecvTimeoutError::Disconnected) => wrong.push("the closing thread died".to_string()),
    }
    if !still_granted {
        wrong.push("the device was taken from the running call".to_string());
    }
    match after {
        Ok(false) => {}
        Ok(true) => wrong
            .push("another thread's close returned with the device still the grant's".to_string()),
        Err(_) => wrong.push(format!(
            "another thread's close had not returned {STUCK:?} after the call did"
        )),
    }
    if after.is_ok() {
        closer.join().unwrap();
    }
    let sampled = sampled?;
    if sampled[0] != expected || sampled[1] != expected {
        wrong.push("the call whose grant was closed twice sampled otherwise".to_string());
    }
    if backend.has_live_grant() {
        wrong.push("the device is still the grant's after the call returned".to_string());
    }
    grant.end();

    // The port outlives the grant.
    let mut later = managed::admit_weights(&backend, &[&checkpoint.path]);
    if managed::sample_kept(&later, &mut port, &x, SHAPE, &SIGMAS)? != expected {
        wrong.push("a later call on the port sampled otherwise".to_string());
    }
    later.end();
    drop(port);
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(held(&backend), before);
    Ok(())
}

/// One pass of `model`, asked for by a caller that goes through no managed entry.
fn pass_outside_any_call(model: &mut dyn DiffusionModel) -> Result<Vec<f32>> {
    let cond = DiffusionConditioning::default();
    model.forward_raw_host_f32(&latent(), SHAPE, &[0.75], &cond, (0.0, 0.0), None)
}

/// A model loaded for a managed call is run by a call whose grant named its checkpoint,
/// and by no other. The ports here are kept where the runtime keeps a managed model
/// (`Managed`), so every refusal is the runtime's own. That one grant is live on a
/// device says nothing of who is asking: beside it, the call whose grant has closed is
/// refused on its own port, the live call is refused that port, and neither grant
/// loads those weights again, the closed one because it is closed and the live one
/// because it never named them. Each refusal leaves memory as it was and builds
/// nothing. The port is not lost with its grant: a later call that names its checkpoint
/// runs it and gets what the first call got.
///
/// A holder with no call cannot be written here: `Managed` hands its model to nothing
/// but a running call, which the source census holds it to.
#[test]
fn bad_port_on_an_expired_grant_is_refused_while_another_grant_is_live_on_its_device() -> Result<()>
{
    let _device = dinkster_hal::device_test_guard();
    let (first, second) = (
        Checkpoint::write("expired", &UNEVEN),
        Checkpoint::write("live", &UNEVEN),
    );
    let backend = cpu(128 * MIB);
    let before = held(&backend);
    let (x, mut accepted) = (latent(), Vec::new());
    let built = AtomicUsize::new(0);
    let build = |checkpoint: &Checkpoint, key: &str| {
        built.fetch_add(1, Ordering::SeqCst);
        plain_port(&backend, checkpoint, key)
    };

    // Two calls are admitted on one device, each for its own weights, and both run.
    let mut expired = managed::admit_weights(&backend, &[&first.path]);
    let mut theirs = managed::load_kept(&expired, &first.path, || build(&first, "bad.expired"))?;
    let live = managed::admit_weights(&backend, &[&second.path]);
    let mut ours = managed::load_kept(&live, &second.path, || build(&second, "valid.live"))?;
    let first_sampled = managed::sample_kept(&expired, &mut theirs, &x, SHAPE, &SIGMAS)?;
    let sampled = managed::sample_kept(&live, &mut ours, &x, SHAPE, &SIGMAS)?;
    assert_eq!(built.load(Ordering::SeqCst), 2);

    // The first call ends. One grant is still live on the device, and it is not the one
    // the first call's port was loaded for.
    expired.end();
    challenge(
        &backend,
        &mut accepted,
        "a call on the expired grant, with its own port",
        || managed::sample_kept(&expired, &mut theirs, &x, SHAPE, &SIGMAS),
    );
    challenge(
        &backend,
        &mut accepted,
        "a call on the live grant with the expired grant's port, whose weights it never named",
        || managed::sample_kept(&live, &mut theirs, &x, SHAPE, &SIGMAS),
    );
    challenge(
        &backend,
        &mut accepted,
        "a load on the expired grant",
        || managed::load_kept(&expired, &first.path, || build(&first, "bad.expired-again")),
    );
    challenge(
        &backend,
        &mut accepted,
        "a load on the live grant of the weights only the expired grant named",
        || managed::load_kept(&live, &first.path, || build(&first, "bad.unnamed")),
    );
    assert!(
        accepted.is_empty(),
        "accepted while another grant was live on the device: {accepted:#?}"
    );
    assert_eq!(
        built.load(Ordering::SeqCst),
        2,
        "a refused load built its port"
    );
    // The live call is not disturbed by any of it.
    assert_eq!(
        managed::sample_kept(&live, &mut ours, &x, SHAPE, &SIGMAS)?,
        sampled
    );

    // A later call that names the first port's checkpoint runs it, beside the live one.
    let mut later = managed::admit_weights(&backend, &[&first.path]);
    assert_eq!(
        managed::sample_kept(&later, &mut theirs, &x, SHAPE, &SIGMAS)?,
        first_sampled
    );
    later.end();

    // What each call left goes with its port.
    drop((theirs, ours, live));
    assert_eq!(held(&backend), before);
    Ok(())
}

#[test]
fn bad_port_loaded_without_a_grant_is_refused_once_its_device_is_managed() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let (old, new) = (
        Checkpoint::write("ungranted", &UNEVEN),
        Checkpoint::write("granted", &UNEVEN),
    );
    let backend = cpu(128 * MIB);
    let before = held(&backend);
    let (x, mut accepted) = (latent(), Vec::new());

    // A caller that manages its own device loads and runs without a grant.
    let mut ungranted =
        managed::load_ungranted(&backend, || plain_port(&backend, &old, "bad.ungranted"))?;
    assert_eq!(
        pass_outside_any_call(&mut *ungranted)?,
        expected_forward(&old.blocks, &[], &x, 0.75)
    );
    ungranted.leave_workspace_idle();

    // The device is then given to a managed call, for other weights. A runtime that
    // declines, because a model loaded without a grant lives on the device, keeps the two
    // apart at that door instead: the refusal takes nothing, and the handle goes on
    // running for the caller that loaded it.
    let asked = watch(&backend);
    let mut live = match managed::try_admit_weights(&backend, &[&new.path]) {
        Ok(live) => live,
        Err(error) => {
            assert!(
                untouched(&backend, asked),
                "the device was refused to a managed call only after memory was taken: {error:#}"
            );
            assert_eq!(
                pass_outside_any_call(&mut *ungranted)?,
                expected_forward(&old.blocks, &[], &x, 0.75)
            );
            ungranted.leave_workspace_idle();
            drop(ungranted);
            assert_eq!(held(&backend), before);
            return Ok(());
        }
    };
    let mut ours = managed::load(Some(&live), || plain_port(&backend, &new, "valid.granted"))?;
    let sampled = managed::sample(Some(&live), &mut *ours, &x, SHAPE, &SIGMAS)?;
    ours.leave_workspace_idle();

    // The handle from before holds no grant, and the live one was not admitted for its
    // weights.
    challenge(
        &backend,
        &mut accepted,
        "a pass on the handle loaded without a grant, through no managed entry",
        || pass_outside_any_call(&mut *ungranted),
    );
    challenge(
        &backend,
        &mut accepted,
        "a call on the live grant with the handle loaded without a grant",
        || managed::sample(Some(&live), &mut *ungranted, &x, SHAPE, &SIGMAS),
    );
    challenge(
        &backend,
        &mut accepted,
        "handing the live grant a handle whose weights it was not admitted for",
        || managed::rebind(&live, &mut *ungranted, &old.path),
    );
    challenge(
        &backend,
        &mut accepted,
        "a load without a grant on the managed device",
        || {
            managed::load_ungranted(&backend, || {
                plain_port(&backend, &old, "bad.ungranted-again")
            })
        },
    );
    assert_eq!(
        managed::sample(Some(&live), &mut *ours, &x, SHAPE, &SIGMAS)?,
        sampled
    );
    assert!(
        accepted.is_empty(),
        "accepted on a device a managed call holds: {accepted:#?}"
    );

    ours.leave_workspace_idle();
    drop((ungranted, ours));
    live.end();
    assert_eq!(held(&backend), before);
    Ok(())
}

/// A port type that states it keeps no weights on the host, for a checkpoint whose layout
/// puts them there. The statement and the layout are both known before a weight is read,
/// so the contradiction is refused there, like a type that states nothing: the host and
/// device peaks stay where they were. Finding it after the load and undoing the load is
/// not that refusal.
#[test]
fn bad_port_that_states_an_absence_its_layout_contradicts_is_refused_before_its_weights_are_read() {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("false-absence", &UNEVEN);
    let backend = cpu(64 * MIB);
    let mut grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    let before = watch(&backend);
    let stated = managed::Declares::NoHostWeights { layout: &UNEVEN };
    let outcome = managed::load_as(Some(&grant), stated, || {
        plain_port(&backend, &checkpoint, "bad.false-absence")
    });
    refused(
        &backend,
        before,
        "a load of a port type that states no host weights for a layout that has them",
        outcome,
    );
    grant.end();
}

/// What another call, on a device and a grant of its own, saw while a load beside it was
/// built and refused.
struct Beside {
    /// Whether each of its samples equalled the one it took alone.
    same: Vec<bool>,
    /// Host bytes each of its owners held before and after, owner by owner.
    owned: [Vec<usize>; 2],
    /// What its device pool held before and after.
    device: [[usize; 6]; 2],
}

/// A lie that shows only once the model is built: the type states its resources and the
/// loaded model denies holding the weights it holds. Nothing known before the load tells,
/// so this one may be found after it. It is then refused before the caller gets a handle,
/// what it took is given back, and a call running beside it on another device is left as
/// it was. Kept apart from the refusals that take nothing: here the load is seen to have
/// taken memory, through the model's own owners, and to have returned it. Nothing is
/// read off the host pool's total, which the other call shares.
#[test]
fn bad_port_whose_lie_shows_only_once_it_is_built_is_refused_unpublished_beside_a_running_call(
) -> Result<()> {
    use std::sync::mpsc::channel;
    let _device = dinkster_hal::device_test_guard();
    let (ours, theirs) = (
        Checkpoint::write("lie-found-late", &UNEVEN),
        Checkpoint::write("beside", &UNEVEN),
    );
    let (backend, other) = (cpu(64 * MIB), cpu(64 * MIB));
    let empty = held(&backend).device;
    let x = latent();
    let (ready, is_ready) = channel::<()>();
    let (built, was_built) = channel::<()>();
    let (ran, has_run) = channel::<()>();
    let (stop, stopped) = channel::<()>();

    let (outcome, taken, beside, honest) = std::thread::scope(|scope| {
        // The call beside: loaded and sampled alone first, then again while the lying
        // load stands built, and until that load has been dealt with.
        let (other, theirs, x) = (&other, &theirs, &x);
        let beside = scope.spawn(move || -> Result<Beside> {
            let mut grant = managed::admit_weights(other, &[&theirs.path]);
            let mut model =
                managed::load(Some(&grant), || plain_port(other, theirs, "valid.beside"))?;
            let alone = managed::sample(Some(&grant), &mut *model, x, SHAPE, &SIGMAS)?;
            model.leave_workspace_idle();
            let owners = model.host_weight_owners();
            let owned =
                || -> Vec<usize> { owners.iter().map(|owner| owner.held_host_bytes()).collect() };
            let (owned_before, device_before) = (owned(), held(other).device);
            ready.send(()).unwrap();
            let mut same = Vec::new();
            let mut again = |model: &mut dyn DiffusionModel| -> Result<()> {
                same.push(managed::sample(Some(&grant), model, x, SHAPE, &SIGMAS)? == alone);
                model.leave_workspace_idle();
                Ok(())
            };
            was_built.recv().unwrap();
            again(&mut *model)?;
            ran.send(()).unwrap();
            while stopped.try_recv().is_err() {
                again(&mut *model)?;
            }
            again(&mut *model)?;
            let beside = Beside {
                same,
                owned: [owned_before, owned()],
                device: [device_before, held(other).device],
            };
            drop(model);
            grant.end();
            Ok(beside)
        });

        is_ready.recv().unwrap();
        let mut grant = managed::admit_weights(&backend, &[&ours.path]);
        // What the lying model held, asked of its own owners while it stood built.
        let mut taken: Vec<(std::sync::Weak<dyn HostWeightOwner>, usize)> = Vec::new();
        let outcome = managed::load(Some(&grant), || {
            let port = SyntheticPort::load(
                &backend,
                &ours,
                "bad.lie-found-late",
                &[],
                Fault::DeniesOwnership,
            )?;
            for owner in port.owners() {
                taken.push((Arc::downgrade(&owner), owner.held_host_bytes()));
            }
            // The other call samples once while this model is built and not yet judged.
            built.send(()).unwrap();
            has_run.recv().unwrap();
            boxed(port)
        })
        .map(drop);
        // The refusal leaves the call able to load what it declared honestly.
        let honest = outcome.is_err().then(|| -> Result<bool> {
            let mut model = managed::load(Some(&grant), || {
                plain_port(&backend, &ours, "valid.lie-found-late")
            })?;
            let sampled = managed::sample(Some(&grant), &mut *model, &x, SHAPE, &SIGMAS)?;
            model.leave_workspace_idle();
            Ok(sampled.iter().all(|value| value.is_finite()))
        });
        grant.end();
        stop.send(()).unwrap();
        (outcome, taken, beside.join().unwrap(), honest)
    });

    let beside = beside?;
    let held_while_built: usize = taken.iter().map(|(_, bytes)| bytes).sum();
    assert!(
        held_while_built >= UNEVEN.iter().sum::<usize>(),
        "the model was not built: its owners held {held_while_built} host bytes"
    );
    let refusal = match outcome {
        Ok(()) => panic!(
            "a model that denies the {held_while_built} host bytes it holds was handed to its \
             caller"
        ),
        Err(refusal) => refusal,
    };
    // Given back: no owner of the refused model is left, and its device holds nothing.
    let left: usize = taken
        .iter()
        .filter_map(|(owner, _)| owner.upgrade())
        .map(|owner| owner.held_host_bytes())
        .sum();
    assert_eq!(
        left, 0,
        "{refusal:#}: the refused model's owners still hold"
    );
    assert_eq!(held(&backend).device, empty, "{refusal:#}");
    assert!(
        honest.unwrap()?,
        "the call could not load honestly afterwards"
    );
    // The call beside ran throughout and is as it was.
    assert!(beside.same.len() >= 2 && beside.same.iter().all(|&same| same));
    assert_eq!(beside.owned[0], beside.owned[1]);
    assert_eq!(beside.device[0], beside.device[1]);
    Ok(())
}

/// A port type that states nothing of the memory it holds. Nothing has to be built to
/// know that, so the refusal comes before a weight is read: the host and device peaks
/// during the call stay where they were, and a load that is undone afterwards fails.
#[test]
fn bad_port_that_declares_nothing_is_refused_before_its_weights_are_read() {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("undeclared", &UNEVEN);
    let backend = cpu(64 * MIB);
    let mut grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    let before = watch(&backend);
    let outcome = managed::load_as(Some(&grant), managed::Declares::Nothing, || {
        let port = SyntheticPort::load(&backend, &checkpoint, "bad.undeclared", &[], Fault::None)?;
        Ok(Box::new(SilentPort(port)) as Box<dyn DiffusionModel>)
    });
    refused(
        &backend,
        before,
        "a load of a port type that declares nothing of the memory it holds",
        outcome,
    );
    grant.end();
}

/// Whether a load was refused for what the checkpoint's family states of its memory, or
/// for having no family the runtime knows, and not for anything it found while loading.
fn refused_for_its_family(error: &str) -> bool {
    ["declared", "ported", "detect"]
        .iter()
        .any(|word| error.contains(word))
}

/// The control above puts a port type that declares nothing through an entry this file
/// composes, because the runtime loads only checkpoints of families it knows and no port
/// defined here can go through that load. This one goes through that load itself. A call
/// declares a checkpoint whose header names a family that states nothing, or no family
/// at all. It is refused from the header: no weight is read and no memory is taken, even
/// for a moment. A load that fails further on, for want of a tensor, is not that refusal.
#[test]
fn a_checkpoint_of_a_family_that_states_nothing_is_refused_from_its_header() {
    let _device = dinkster_hal::device_test_guard();
    // Tensor names by which the runtime tells each family from a header.
    let families: [(&str, &[&str]); 7] = [
        (
            "wan",
            &["patch_embedding.weight", "blocks.0.self_attn.q.weight"],
        ),
        (
            "hunyuan-video",
            &[
                "img_in.proj.weight",
                "txt_in.input_embedder.weight",
                "double_blocks.0.img_attn.qkv.weight",
            ],
        ),
        ("flux2", &["double_blocks.0.img_attn.qkv.weight"]),
        (
            "chroma",
            &[
                "double_blocks.0.img_attn.qkv.weight",
                "distilled_guidance_layer.in_proj.weight",
            ],
        ),
        (
            "ltx2",
            &["patchify_proj.weight", "audio_patchify_proj.weight"],
        ),
        ("conv-unet", &["input_blocks.0.0.weight"]),
        ("no-family", &["blk.0.raw"]),
    ];
    let named = |tensors: &[&str]| -> Vec<(String, usize)> {
        tensors
            .iter()
            .map(|tensor| (tensor.to_string(), 4096))
            .collect()
    };
    let mut wrong = Vec::new();
    for (family, tensors) in families {
        let checkpoint = Checkpoint::write_tensors(family, &named(tensors));
        let backend = cpu(64 * MIB);
        let empty = held(&backend);
        let mut grant = managed::admit_weights(&backend, &[&checkpoint.path]);
        let before = watch(&backend);
        match managed::load_checkpoint(&grant, &backend, &checkpoint.path) {
            Ok(_) => wrong.push(format!("{family}: loaded")),
            Err(error) => {
                let error = format!("{error:#}");
                if !untouched(&backend, before) {
                    wrong.push(format!(
                        "{family}: refused only after memory was taken: {error}"
                    ));
                } else if !refused_for_its_family(&error) {
                    wrong.push(format!(
                        "{family}: not refused for what its family states; the load went on \
                         and failed with: {error}"
                    ));
                }
            }
        }
        grant.end();
        assert_eq!(held(&backend), empty, "{family} left memory behind");
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    // A family that states what it holds is let through to its load. This file has no
    // weights for one, so the load fails for want of them, which is another failure
    // than the refusal above, and leaves nothing behind.
    let checkpoint = Checkpoint::write_tensors(
        "flux1",
        &named(&[
            "double_blocks.0.img_attn.qkv.weight",
            "double_blocks.0.img_mod.lin.weight",
        ]),
    );
    let backend = cpu(64 * MIB);
    let before = held(&backend);
    let mut grant = managed::admit_weights(&backend, &[&checkpoint.path]);
    if let Err(error) = managed::load_checkpoint(&grant, &backend, &checkpoint.path) {
        let error = format!("{error:#}");
        assert!(
            !refused_for_its_family(&error),
            "a family that states what it holds was refused for it: {error}"
        );
    }
    grant.end();
    assert_eq!(held(&backend), before);
}

#[test]
fn valid_port_handed_to_a_later_grant_runs_again_and_leaves_nothing_behind() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let checkpoint = Checkpoint::write("handed-over", &UNEVEN);
    let backend = cpu(64 * MIB);
    let before = held(&backend);
    let x = latent();

    let mut first = managed::admit_weights(&backend, &[&checkpoint.path]);
    let mut model = managed::load(Some(&first), || {
        plain_port(&backend, &checkpoint, "valid.handed-over")
    })?;
    let sampled = managed::sample(Some(&first), &mut *model, &x, SHAPE, &SIGMAS)?;
    model.leave_workspace_idle();
    first.end();
    let kept = held(&backend);

    // A later call admitted for the same weights takes the handle over: nothing is
    // loaded again, and it computes what it computed before.
    for _ in 0..2 {
        let mut later = managed::admit_weights(&backend, &[&checkpoint.path]);
        managed::rebind(&later, &mut *model, &checkpoint.path)?;
        assert_eq!(held(&backend).host, kept.host);
        assert_eq!(
            managed::sample(Some(&later), &mut *model, &x, SHAPE, &SIGMAS)?,
            sampled
        );
        model.leave_workspace_idle();
        later.end();
    }

    // With every grant ended the handle still answers for its weights, and unloading it
    // leaves nothing.
    let owned: usize = model
        .host_weight_owners()
        .iter()
        .map(|owner| owner.held_host_bytes())
        .sum();
    assert_eq!(held(&backend).host - before.host, owned);
    drop(model);
    assert_eq!(held(&backend), before);
    Ok(())
}
