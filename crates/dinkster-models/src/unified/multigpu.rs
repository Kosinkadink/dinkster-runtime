//! Multi-GPU Diffusion Workgroup and Borrowed Per-Device Gang Sampling (`UniversalMultiGpuEngine`).

use super::*;

#[cfg(test)]
mod tests;

pub(super) struct SequenceRanks<'a, M> {
    pub models: Vec<&'a mut M>,
    pub contexts: Vec<dinkster_nn::ExecutionContext>,
    pub clique: Arc<dinkster_hal::multigpu::MultiGpuCommClique>,
    pub config: dinkster_nn::Usp2dConfig,
}

impl<'a, M: DiffusionModel> SequenceRanks<'a, M> {
    pub fn new(
        first: &'a mut M,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        capacity: impl FnOnce(&mut [&mut M], dinkster_nn::Usp2dConfig) -> Result<usize>,
    ) -> Result<Self> {
        let mut models = vec![first];
        for peer in peers {
            models.push(
                (&mut **peer as &mut dyn std::any::Any)
                    .downcast_mut::<M>()
                    .context("Sequence ranks must use the same model family")?,
            );
        }
        let backends: Vec<_> = models.iter().map(|m| m.backend().clone()).collect();
        if !crate::distinct_gpus(&backends) || backends[0].kind() != dinkster_hal::BackendKind::Cuda
        {
            bail!("Sequence splitting requires distinct CUDA GPUs");
        }
        let bytes = capacity(&mut models, config)?;
        let contexts = backends
            .iter()
            .map(dinkster_nn::ExecutionContext::from_backend)
            .collect();
        // Ranks exchange through host memory only where the sample's plan chose that,
        // and then all of them do.
        use dinkster_hal::multigpu::MultiGpuCommClique as Clique;
        let clique = match config.through_host {
            true => Clique::through_host_memory(backends, 16384, bytes)?,
            false => Clique::new(backends, 16384, bytes)?,
        };
        config.ensure_runs_in(&clique)?;
        Ok(Self {
            models,
            contexts,
            clique,
            config,
        })
    }
}

fn split_guidance<T>(
    mode: MultiGpuDiffusionMode,
    workers: usize,
    cfg_scale: f32,
    negative: Option<&T>,
    has_windows: bool,
) -> Result<Option<&T>> {
    match mode.with_windows(has_windows)? {
        MultiGpuDiffusionMode::Sequence
        | MultiGpuDiffusionMode::Ring { .. }
        | MultiGpuDiffusionMode::Window
        | MultiGpuDiffusionMode::Blocks => Ok(None),
        MultiGpuDiffusionMode::Auto | MultiGpuDiffusionMode::Guidance => {
            Ok(negative.filter(|_| workers >= 2 && (cfg_scale - 1.0).abs() > 1e-6))
        }
    }
}

/// What the offered devices may map.
#[derive(Clone, Copy, Debug)]
pub struct RankBudgets<'a> {
    /// The bytes each offered device may map, in the order they are offered.
    pub granted: &'a [usize],
    /// The bytes a rank maps to keep the whole model on its device: every block it
    /// would otherwise read again each step, and its own adapter factors.
    pub whole: usize,
}

/// Plain strategy names are preferences. A required strategy may be slower, but
/// must never turn into a different benchmark after admission or peer setup.
#[derive(Clone, Copy, Debug)]
pub struct SamplingStrategy {
    pub mode: MultiGpuDiffusionMode,
    pub required: bool,
    exact: Option<usize>,
    /// Relative shares of the block bytes for the stages of a weights split, in stage
    /// order, when the request names them. A share is never zero; the rest is unused.
    shares: [u32; dinkster_hal::multigpu::MAX_WORKGROUP_RANKS],
}

impl SamplingStrategy {
    /// `strategy`, `require:strategy` to reject fallback, and an outer `exact:N:` to
    /// require N devices. `weights` takes the relative share of each device's blocks
    /// after a colon, such as `weights:2,1`: the shares name the devices of the split in
    /// stage order, so there are as many as devices and none is zero. A required split
    /// runs the cut its shares name, each device ending at the block nearest its share,
    /// or fails when a device cannot hold its blocks. A preference lets the devices'
    /// memory move that cut and gives the cut that ran as a reason.
    pub fn parse(value: &str) -> Result<Self> {
        let max = dinkster_hal::multigpu::MAX_WORKGROUP_RANKS;
        let (exact, value) = if let Some(rest) = value.strip_prefix("exact:") {
            let (count, method) = rest.split_once(':').context("Expected exact:count:strategy")?;
            let count = count.parse::<usize>().context("Invalid GPU count")?;
            if !(1..=max).contains(&count) {
                bail!("GPU count must be between 1 and {max}");
            }
            (Some(count), method)
        } else {
            (None, value)
        };
        let forced = value.strip_prefix("require:");
        let (name, listed) = match forced.unwrap_or(value).split_once(':') {
            Some((name, shares)) => (name, Some(shares)),
            None => (forced.unwrap_or(value), None),
        };
        let mode = MultiGpuDiffusionMode::parse(name)?;
        if forced.is_some() && mode == MultiGpuDiffusionMode::Auto {
            bail!("Choose a specific GPU strategy to require");
        }
        let mut shares = [0; dinkster_hal::multigpu::MAX_WORKGROUP_RANKS];
        if let Some(listed) = listed {
            if mode != MultiGpuDiffusionMode::Blocks {
                bail!("Only weights takes shares, as in weights:2,1");
            }
            let listed: Vec<&str> = listed.split(',').collect();
            if !(2..=max).contains(&listed.len()) {
                bail!("weights takes a share for each of 2 to {max} GPUs");
            }
            if exact.is_some_and(|count| count != listed.len()) {
                bail!("exact:{} conflicts with {} weights shares", exact.unwrap(), listed.len());
            }
            for (share, text) in shares.iter_mut().zip(listed) {
                *share = text.trim().parse().ok().filter(|&share| share > 0).with_context(|| {
                    format!("Invalid weights share '{text}': expected a positive whole number")
                })?;
            }
        }
        Ok(Self { mode, required: forced.is_some(), exact, shares })
    }

    /// The shares a weights request names, one for each stage in order.
    pub fn shares(&self) -> Option<&[u32]> {
        let named = self.shares.iter().take_while(|&&share| share > 0).count();
        (named > 0).then(|| &self.shares[..named])
    }
}

impl From<MultiGpuDiffusionMode> for SamplingStrategy {
    fn from(mode: MultiGpuDiffusionMode) -> Self {
        Self { mode, required: false, exact: None, shares: Default::default() }
    }
}

/// What a sample asks of the devices it is offered.
#[derive(Clone, Copy)]
pub struct RankRequest<'a> {
    pub requested: SamplingStrategy,
    /// Attention heads the family's sequence split divides among ranks, if it has one.
    pub sequence_heads: Option<usize>,
    /// What the checkpoint gets of a sequence split when its ranks would round by the
    /// rows each holds, and `None` when they would not.
    pub share_rounding: Option<ShareRounding>,
    pub steps: usize,
    pub cfg: f32,
    pub has_negative: bool,
    pub windows: Option<&'a CompositeWindowPlan>,
    pub controlled: bool,
    /// Whether the family has a forward over a span of blocks, which a weights split runs.
    pub splits_blocks: bool,
}

/// What a sequence split does with a checkpoint whose layers round by the rows of a
/// call (`dinkster_nn::rounds_activations_by_call`): ranks that each hold a share of the
/// tokens do not compute what one device computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareRounding {
    /// No sequence split runs.
    Refused,
    /// A head split runs on request and reports `ROUNDS_BY_SHARE`; Ring does not run.
    HeadSplitReported,
}

impl ShareRounding {
    /// What the checkpoint `st` of `family` gets. A head split runs for Qwen-Image and
    /// for the 14B text-to-video Wan network.
    ///
    /// The evidence is decoded 20-step samples of Qwen-Image and of Wan 2.1 T2V 14B, one
    /// prompt and seed each, whose head split is as far from the full precision
    /// checkpoint as FP8 on one device is (comfy-vibe-station#2374, comment 8114270433).
    /// Wan 2.2's 14B text-to-video checkpoints hold the same tensors, so they are
    /// eligible by their architecture; no sample of them was decoded and nothing is
    /// claimed of their quality. Ring and every other model have no such sample.
    pub fn of(st: &SafetensorsFile, family: DiffusionFamilyKind) -> Result<Option<Self>> {
        if !dinkster_nn::rounds_activations_by_call(st)? {
            return Ok(None);
        }
        let shown = match family {
            DiffusionFamilyKind::QwenImage => true,
            DiffusionFamilyKind::Wan => crate::wan::is_text_to_video_14b(st)?,
            _ => false,
        };
        Ok(Some(if shown { Self::HeadSplitReported } else { Self::Refused }))
    }
}

/// What a sample reports of a head split whose ranks round by the rows each holds.
pub const ROUNDS_BY_SHARE: &str = "each GPU scales this checkpoint's FP8 activations by the \
    tokens it holds, so the output can differ from the one-GPU output, most at few steps";

/// Why a sample does not run the split it asked for, or runs on fewer devices than it
/// was offered. `rank` is the first offered device left out, by its place in the offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankReason {
    OneDevice,
    OnePrediction,
    TwoPredictions,
    WindowCount(usize),
    WindowsFirst,
    NoWindows,
    Controls,
    NoSequenceSplit,
    /// The checkpoint's layers round by the rows of a call, so ranks that each hold a
    /// share of the tokens would not compute what one device computes.
    RoundsByShare,
    PeerAccess { rank: usize },
    Heads { heads: usize, ranks: usize },
    Budget { rank: usize },
    GroupSize,
    /// The offered devices' grants together are less than the model's weights.
    WeightsBudget,
    /// A weights split does not run for the model or the sample as they are.
    Weights(BlockSplitRefused),
}

impl RankReason {
    /// The reason with the device it names called what `name` gives its place.
    fn naming(self, name: impl Fn(usize) -> usize) -> Self {
        match self {
            Self::PeerAccess { rank } => Self::PeerAccess { rank: name(rank) },
            Self::Budget { rank } => Self::Budget { rank: name(rank) },
            other => other,
        }
    }
}

impl std::fmt::Display for RankReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::OneDevice => write!(f, "one GPU is available to this model"),
            Self::OnePrediction => write!(f, "each step needs one prediction"),
            Self::TwoPredictions => write!(f, "split CFG uses two GPUs"),
            Self::WindowCount(1) => write!(f, "context windows run one at a time"),
            Self::WindowCount(count) => write!(f, "no step has more than {count} context windows"),
            Self::WindowsFirst => write!(f, "context windows take precedence"),
            Self::NoWindows => write!(f, "no context windows are set"),
            Self::Controls => write!(f, "sequence splitting does not support control latents"),
            Self::NoSequenceSplit => write!(f, "this model has no sequence split"),
            Self::RoundsByShare => write!(
                f,
                "this checkpoint's FP8 layers round activations by the tokens a GPU holds, \
                 which a sequence split would change"
            ),
            Self::PeerAccess { rank } => {
                write!(f, "GPU {rank} has no usable direct link to the GPUs before it")
            }
            Self::Heads { heads, ranks } => {
                write!(f, "{heads} attention heads do not divide among {ranks} GPUs")
            }
            Self::Budget { rank } => {
                write!(f, "GPU {rank}'s memory grant keeps too little of the model on it")
            }
            Self::GroupSize => write!(
                f,
                "at most {} GPUs work together",
                dinkster_hal::multigpu::MAX_WORKGROUP_RANKS
            ),
            Self::WeightsBudget => {
                write!(f, "the GPUs' memory grants together cannot hold the model's weights")
            }
            Self::Weights(refused) => refused.fmt(f),
        }
    }
}

/// The split a sample runs and the devices that run it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankSelection {
    /// `Auto`, or the accepted sequence or weights split.
    pub mode: MultiGpuDiffusionMode,
    /// The offered devices that run the sample, by their place in the offer, in rank
    /// order: the first is rank zero.
    pub devices: Vec<usize>,
    /// Why the requested split does not run.
    pub declined: Option<RankReason>,
    /// Why fewer devices run than were offered.
    pub limit: Option<RankReason>,
    /// The head split that runs reports `ROUNDS_BY_SHARE`.
    pub rounds_by_share: bool,
    /// The first device of a Ring split, by its place in the offer, that has no direct
    /// link to those before it. Every device of the split then passes its keys and
    /// values to the next through host memory, also where two of them have a link, and
    /// `mode` says so. Only a required Ring is given this, and its reason warns of it.
    pub through_host: Option<usize>,
}

impl RankSelection {
    pub fn ranks(&self) -> usize {
        self.devices.len()
    }

    pub fn split(&self, windowed: bool) -> &'static str {
        match self.mode {
            _ if self.ranks() == 1 => "single",
            mode if mode.is_sequence() || mode == MultiGpuDiffusionMode::Blocks => mode.as_str(),
            _ if windowed => "window",
            _ => "guidance",
        }
    }

    /// Empty when the requested split runs on every offered device, over direct links,
    /// as one device would run the sample.
    pub fn reason(&self) -> String {
        self.reason_naming(|place| place)
    }

    /// `reason` with each device called what `name` gives its place in the offer.
    pub fn reason_naming(&self, name: impl Fn(usize) -> usize) -> String {
        // One cause can both decline the request and limit what runs in its place.
        let limit = self.limit.filter(|&limit| Some(limit) != self.declined);
        let mut parts: Vec<_> =
            self.declined.iter().chain(&limit).map(|r| r.naming(&name).to_string()).collect();
        parts.extend(self.rounds_by_share.then(|| ROUNDS_BY_SHARE.to_string()));
        if let Some(place) = self.through_host {
            parts.push(format!(
                "GPU {} has no usable direct link to the GPUs before it, so every GPU of Ring \
                 passes keys and values through host memory. Warning: this is slower than a \
                 direct link and may be slower than one GPU",
                name(place)
            ));
        }
        parts.join("; ")
    }
}

/// The offered devices a sample can use.
struct Offer<'a, A> {
    /// The devices with room for the model that one workgroup can hold, by their place
    /// in the offer and in its order.
    roomy: Vec<usize>,
    /// The first device that is left out for what it was granted, if one is.
    small: Option<usize>,
    /// The devices that were granted any memory, as `roomy` lists its own. A weights
    /// split gives each of them the blocks its grant holds, so a small grant takes part.
    granted: Vec<usize>,
    budgets: Option<RankBudgets<'a>>,
    access: A,
}

impl<'a, A: Fn(usize, usize) -> bool> Offer<'a, A> {
    /// Chooses the devices with room from what each was granted, whatever order they
    /// are offered in.
    ///
    /// A device has room when it is granted enough to hold the whole model, or, when
    /// no device is, as much as the one that is granted the most. The selection knows
    /// the model's size but not the working memory or the step time of the sample, so
    /// it cannot tell what a smaller grant can run. Measured on two 96 GiB cards, a
    /// device granted less than another ran split CFG slower than one device for
    /// Flux.1, was refused memory under Ring attention for MiniMax-H3, or could not
    /// load. A device that is granted nothing never has room.
    ///
    /// A `required` request, which a count of devices is too, takes every device that
    /// was granted memory to have room. Without budgets every offered device is taken
    /// to hold the model.
    fn new(offered: usize, budgets: Option<RankBudgets<'a>>, required: bool, access: A) -> Result<Self> {
        let mut roomy: Vec<usize> = (0..offered).collect();
        let mut granted = roomy.clone();
        if let Some(budgets) = budgets {
            granted.retain(|&device| budgets.granted[device] > 0);
            let most = budgets.granted.iter().copied().max().unwrap_or(0);
            if most == 0 {
                bail!("No offered device was granted memory for the model");
            }
            // An unequal grant can still stream. Only the allocator knows the
            // actual minimum, and it enforces each grant even for forced runs.
            let enough = if required { 1 } else { most.min(budgets.whole).max(1) };
            roomy.retain(|&device| budgets.granted[device] >= enough);
        }
        let small = (0..offered).find(|device| !roomy.contains(device));
        roomy.truncate(dinkster_hal::multigpu::MAX_WORKGROUP_RANKS);
        granted.truncate(dinkster_hal::multigpu::MAX_WORKGROUP_RANKS);
        Ok(Self { roomy, small, granted, budgets, access })
    }

    /// The devices of a requested weights split, in stage order, and why they are fewer
    /// than offered, or why the split cannot run. Shares the request names are one for
    /// each device of the split, so a request that names more than can run is an error.
    ///
    /// What each device's grant holds beside its blocks is not known here, so only a
    /// split whose grants together are less than the weights is ruled out for memory.
    /// The cut is chosen, and can still be refused, when the devices are measured.
    fn blocks(
        &self,
        request: &RankRequest<'_>,
        offered: usize,
    ) -> Result<std::result::Result<(Vec<usize>, Option<RankReason>), RankReason>> {
        use RankReason as Reason;
        let stages = match request.requested.shares() {
            Some(shares) if shares.len() > self.granted.len() => bail!(
                "The weights shares name {} GPUs, but {} can take part",
                shares.len(),
                self.granted.len()
            ),
            Some(shares) => shares.len(),
            None => self.granted.len(),
        };
        let outside = match (0..offered).find(|device| !self.granted.contains(device)) {
            Some(rank) => Reason::Budget { rank },
            None => Reason::GroupSize,
        };
        Ok(if !request.splits_blocks {
            Err(Reason::Weights(BlockSplitRefused::Unsupported))
        } else if request.windows.is_some() {
            Err(Reason::WindowsFirst)
        } else if request.controlled {
            Err(Reason::Weights(BlockSplitRefused::Controls))
        } else if offered == 1 {
            Err(Reason::OneDevice)
        } else if stages < 2 {
            Err(outside)
        } else if self.budgets.is_some_and(|budgets| {
            let all = self.granted[..stages].iter().map(|&device| budgets.granted[device]);
            all.fold(0usize, usize::saturating_add) < budgets.whole
        }) {
            Err(Reason::WeightsBudget)
        } else {
            let named = request.requested.shares().is_some();
            Ok((self.granted[..stages].to_vec(), (!named && stages < offered).then_some(outside)))
        })
    }

    /// Why the devices without room are left out of work that could use them.
    fn outside(&self) -> RankReason {
        match self.small {
            Some(rank) => RankReason::Budget { rank },
            None => RankReason::GroupSize,
        }
    }

    /// The devices of a requested sequence split, why they are fewer than offered, and
    /// the first of them a Ring split reaches through host memory
    /// (`RankSelection::through_host`), or why the split cannot run.
    #[allow(clippy::type_complexity)]
    fn sequence(
        &self,
        request: &RankRequest<'_>,
        offered: usize,
    ) -> std::result::Result<(Vec<usize>, Option<RankReason>, Option<usize>), RankReason> {
        use RankReason as Reason;
        let heads = request.sequence_heads.ok_or(Reason::NoSequenceSplit)?;
        let ring = matches!(request.requested.mode, MultiGpuDiffusionMode::Ring { .. });
        match request.share_rounding {
            Some(ShareRounding::HeadSplitReported) if !ring => {}
            Some(_) => return Err(Reason::RoundsByShare),
            None => {}
        }
        if request.windows.is_some() {
            return Err(Reason::WindowsFirst);
        }
        if request.controlled {
            return Err(Reason::Controls);
        }
        if offered == 1 {
            return Err(Reason::OneDevice);
        }
        // The first device without a direct link in both directions to those before it.
        let unlinked = (1..self.roomy.len()).find(|&next| {
            let (peers, device) = (&self.roomy[..next], self.roomy[next]);
            peers.iter().any(|&peer| !(self.access)(device, peer) || !(self.access)(peer, device))
        });
        // A head split writes from a kernel into every peer's memory, so it needs that
        // link between every pair. Ring only hands one device's keys and values to the
        // next, which it also does through host memory. What that costs a step is not
        // measured, so only a required Ring runs without the link; a preference for
        // Ring gives way as a head split does.
        let through_host = unlinked.filter(|_| ring && request.requested.required);
        let linked = match through_host {
            Some(_) => self.roomy.len(),
            None => unlinked.unwrap_or(self.roomy.len()),
        };
        let outside = match self.roomy.get(linked) {
            Some(&rank) => Reason::PeerAccess { rank },
            None => self.outside(),
        };
        // No memory grant lets a split run without a link, so the link is the reason
        // when a grant stands in the way as well. A sampler under no grant is given no
        // budgets and names the link too.
        if linked < 2 && matches!(outside, Reason::PeerAccess { .. }) {
            return Err(outside);
        }
        // Ulysses saves less of a step than Ring and loses that to a rank that reads
        // weights again: with one it measured slower than a single device. Without a
        // count the devices with room are granted alike, so the whole model fits all of
        // them or none. A count can take devices that are granted differently.
        if let Some(budgets) = self.budgets.filter(|b| {
            let low = self.roomy.iter().any(|&device| b.granted[device] < b.whole);
            !request.requested.required && !ring && low
        }) {
            let rank = budgets.granted.iter().position(|&bytes| bytes < budgets.whole);
            return Err(Reason::Budget { rank: rank.unwrap_or(0) });
        }
        // Only Ulysses partitions heads. Ring partitions tokens and pads the tail.
        let ranks = if ring {
            Some(linked).filter(|&n| n >= 2)
        } else {
            (2..=linked).rev().find(|&n| heads.is_multiple_of(n))
        };
        let through_host = through_host.map(|next| self.roomy[next]);
        match ranks {
            Some(ranks) if ranks < linked => {
                Ok((self.roomy[..ranks].to_vec(), Some(Reason::Heads { heads, ranks: linked }), None))
            }
            Some(ranks) => {
                let limit = (ranks < offered).then_some(outside);
                Ok((self.roomy[..ranks].to_vec(), limit, through_host))
            }
            None if linked >= 2 => Err(Reason::Heads { heads, ranks: linked }),
            None => Err(outside),
        }
    }
}

/// Choose the split and the devices for one sample. Every caller that plans or runs a
/// sample uses this, before devices are reserved and again when they are granted.
///
/// `budgets` say what each of the `offered` devices may map. The devices chosen from
/// them are the same whatever order they are offered in: only those with room for the
/// model, as `Offer::new` tells them. A count of devices (`exact`) is the exception: it
/// takes the first that many that were granted memory, in the order offered. Without
/// budgets every offered device is taken to hold the model. `access` says whether one
/// offered device can read another's memory directly.
///
/// Sequence and weights splits run only on request. A head split, and a preference for
/// Ring, take only devices with direct links between them. A required Ring takes
/// devices without them too, passes keys and values through host memory, and warns in
/// its reason that this is slow. Nothing else runs a sequence split without direct
/// links. A weights split takes every device that was granted memory, in the order offered, which is its stage order. Otherwise
/// active windows are shared out first, then the two predictions of CFG. An unavailable
/// preference falls back in that order. A required split fails instead, including when
/// peer setup fails at dispatch.
pub fn select_ranks(
    request: &RankRequest<'_>,
    offered: usize,
    budgets: Option<RankBudgets<'_>>,
    access: impl Fn(usize, usize) -> bool,
) -> Result<RankSelection> {
    if offered == 0 || budgets.is_some_and(|b| b.granted.len() != offered) {
        bail!("Expected at least one device and one budget for each");
    }
    let strategy = request.requested;
    let mut offer = Offer::new(offered, budgets, strategy.required || strategy.exact.is_some(), access)?;
    if let Some(count) = strategy.exact {
        if offer.roomy.len() < count {
            bail!("Requested exactly {count} GPUs, but only {} have memory available", offer.roomy.len());
        }
        offer.roomy.truncate(count);
        offer.granted.truncate(count);
    }
    let selection = choose_split(request, strategy.exact.unwrap_or(offered), offer)?;
    let actual = selection.split(request.windows.is_some());
    let wanted = strategy.mode.as_str();
    if strategy.required && actual != wanted {
        let reason = selection.declined.or(selection.limit).unwrap_or(RankReason::OneDevice);
        bail!("Cannot run required GPU strategy {wanted}: {reason}");
    }
    if let Some(count) = strategy.exact {
        if selection.ranks() != count {
            bail!("Requested exactly {count} GPUs, but {actual} uses {}: {}", selection.ranks(), selection.reason());
        }
    }
    Ok(selection)
}

fn choose_split(
    request: &RankRequest<'_>,
    offered: usize,
    offer: Offer<'_, impl Fn(usize, usize) -> bool>,
) -> Result<RankSelection> {
    use RankReason as Reason;
    let declined = match request.requested.mode {
        MultiGpuDiffusionMode::Auto => None,
        MultiGpuDiffusionMode::Guidance => request.windows.map(|_| Reason::WindowsFirst),
        MultiGpuDiffusionMode::Window => request.windows.is_none().then_some(Reason::NoWindows),
        mode @ MultiGpuDiffusionMode::Blocks => match offer.blocks(request, offered)? {
            Ok((devices, limit)) => {
                let (rounds_by_share, through_host) = (false, None);
                return Ok(RankSelection { mode, devices, declined: None, limit, rounds_by_share, through_host })
            }
            Err(reason) => Some(reason),
        },
        mode => match offer.sequence(request, offered) {
            Ok((devices, limit, through_host)) => {
                let mode = match mode {
                    MultiGpuDiffusionMode::Ring { fp8, .. } => {
                        MultiGpuDiffusionMode::Ring { fp8, through_host: through_host.is_some() }
                    }
                    mode => mode,
                };
                let rounds_by_share = request.share_rounding.is_some();
                return Ok(RankSelection { mode, devices, declined: None, limit, rounds_by_share, through_host })
            }
            Err(reason) => Some(reason),
        },
    };
    // Parallel lanes finish a step when the slowest does.
    let lanes = offer.roomy.len();
    // Windows count as parallel work even when one covers the clip, but only joint
    // steps can share them out; sequential carry stays on rank zero.
    let (wanted, cause) = match request.windows {
        Some(plan) => {
            let mut most = 1;
            if plan.is_active() {
                // Window counts can change when the context schedule shifts between steps.
                for step in plan.warmup_config().sequential_steps..request.steps {
                    most = most.max(plan.windows_for_step(step)?.len());
                    if most >= lanes {
                        break;
                    }
                }
            }
            (most, Reason::WindowCount(most))
        }
        None if request.has_negative && (request.cfg - 1.0).abs() > 1e-6 => {
            (2, Reason::TwoPredictions)
        }
        None => (1, Reason::OnePrediction),
    };
    let devices = offer.roomy[..wanted.min(lanes)].to_vec();
    // A device left out before one that runs is the reason the sample is where it is.
    let passed_over = offer.small.filter(|small| devices.last().is_some_and(|last| small < last));
    let limit = (devices.len() < offered).then(|| match passed_over {
        Some(rank) => Reason::Budget { rank },
        None if wanted <= lanes => cause,
        None => offer.outside(),
    });
    let mode = MultiGpuDiffusionMode::Auto;
    Ok(RankSelection { mode, devices, declined, limit, rounds_by_share: false, through_host: None })
}

/// Raw model calls already supply the timestep. Only sampler calls need sigma conversion.
#[derive(Clone, Copy, Debug)]
pub enum StepInput {
    RawTimestep,
    Sigma { max_sigma: f32 },
}

#[derive(Clone, Debug)]
pub struct UniversalRankTaskCond {
    pub cond: DiffusionConditioning,
    pub batch_size: usize,
    pub full_frames: usize,
    pub full_spatial_hw: (usize, usize),
    pub input: StepInput,
}

impl UniversalRankTaskCond {
    fn new(
        cond: &DiffusionConditioning,
        shape: DiffusionTensorShape,
        input: StepInput,
        negative: bool,
    ) -> Self {
        Self {
            cond: cond.clone().as_uncond_lane(negative || cond.is_uncond_lane),
            batch_size: shape.b,
            full_frames: shape.f.max(1),
            full_spatial_hw: (shape.h, shape.w),
            input,
        }
    }
}

pub struct UniversalDiffusionRank {
    model: Box<dyn DiffusionModel>,
    load_s: f64,
}

impl UniversalDiffusionRank {
    pub fn new(model: Box<dyn DiffusionModel>, load_s: f64) -> Self {
        Self { model, load_s }
    }
}

impl MultiGpuRankEvaluator for UniversalDiffusionRank {
    type Cond = UniversalRankTaskCond;

    fn num_resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }

    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn eval_rank_velocity(
        &mut self,
        primary_x: &[f32],
        secondary_x: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &Self::Cond,
        geo: LatentGeometry,
        window: Option<&JointWindow>,
        out_primary: &mut [f32],
        out_secondary: &mut [f32],
    ) -> Result<()> {
        // A rank that last ran its blocks of a weights split holds only those.
        if let Some(stage) = self.model.block_stage().filter(|stage| stage.block_window().is_some()) {
            stage.set_block_window(None)?;
        }
        let b = cond.batch_size.max(1);
        let f_sub = geo.vid_f.max(1);
        let fhw = (f_sub * geo.vid_h * geo.vid_w).max(1);
        let c_actual = (primary_x.len() / (b * fhw)).max(self.model.out_channels());
        let shape = DiffusionTensorShape {
            b,
            c: c_actual,
            f: f_sub,
            h: geo.vid_h,
            w: geo.vid_w,
        };
        let p = self.model.patch_size().max(1);
        let (tile_off, y_norm, x_norm, t_indices_opt) = if let Some(jw) = window {
            let y0 = jw.h_indices.first().copied().unwrap_or(0);
            let x0 = jw.w_indices.first().copied().unwrap_or(0);
            let fh = cond.full_spatial_hw.0.max(1) as f32;
            let fw = cond.full_spatial_hw.1.max(1) as f32;
            let yn = (
                (y0 as f32 / fh).clamp(0.0, 1.0),
                ((y0 + geo.vid_h) as f32 / fh).clamp(0.0, 1.0),
            );
            let xn = (
                (x0 as f32 / fw).clamp(0.0, 1.0),
                ((x0 + geo.vid_w) as f32 / fw).clamp(0.0, 1.0),
            );
            (
                ((y0 / p) as f32, (x0 / p) as f32),
                yn,
                xn,
                Some(jw.eval_t_indices.as_slice()),
            )
        } else {
            ((0.0, 0.0), (0.0, 1.0), (0.0, 1.0), None)
        };
        let full_hw = if window.is_some() {
            Some(cond.full_spatial_hw)
        } else {
            None
        };
        let (vel_p, vel_s) = match cond.input {
            StepInput::RawTimestep => (
                self.model.forward_raw_host_f32(
                    primary_x,
                    shape,
                    &vec![sigma; b],
                    &cond.cond,
                    tile_off,
                    full_hw,
                )?,
                Vec::new(),
            ),
            StepInput::Sigma { max_sigma } => {
                self.model
                    .update_hook_step_scales(sigma, max_sigma, b, None)?;
                self.model.update_control_step(
                    sigma,
                    max_sigma,
                    None,
                    Some(cond.full_frames.max(f_sub)),
                    t_indices_opt,
                    y_norm,
                    x_norm,
                )?;
                self.model.eval_dual_velocity_host_f32(
                    primary_x,
                    secondary_x,
                    shape,
                    geo.aud_t,
                    sigma,
                    &cond.cond,
                    tile_off,
                    full_hw,
                )?
            }
        };
        if vel_p.len() != out_primary.len() {
            bail!(
                "UniversalDiffusionRank output length mismatch: got {}, expected {}",
                vel_p.len(),
                out_primary.len()
            );
        }
        if vel_s.len() != out_secondary.len() {
            bail!(
                "Secondary velocity length mismatch: got {}, expected {}",
                vel_s.len(),
                out_secondary.len()
            );
        }
        out_primary.copy_from_slice(&vel_p);
        out_secondary.copy_from_slice(&vel_s);
        Ok(())
    }
}

/// Persistent replicas that distribute guidance branches or independent windows.
pub struct UniversalMultiGpuEngine {
    workgroup: PersistentDiffusionWorkgroup<UniversalDiffusionRank>,
    adapters: Vec<(crate::DiskSourceStamp, f32)>,
    host_weights: Vec<Arc<dyn dinkster_hal::HostWeightOwner>>,
    family_kind: DiffusionFamilyKind,
    /// Attention heads the model's sequence split divides among ranks, if it has one.
    sequence_heads: Option<usize>,
    /// What the checkpoint gets of a sequence split when its ranks would round by the
    /// rows each holds.
    share_rounding: Option<ShareRounding>,
    media_desc: FamilyMediaDescriptor,
    in_channels: usize,
    out_channels: usize,
    secondary_per_t: (usize, usize),
    context_dim: usize,
    patch_size: usize,
    /// The ranks and shares of the weights split the last sample ran, whose cut those
    /// ranks still hold. None once a sample fails or runs another way.
    block_cut: Option<(Vec<usize>, Option<Vec<u32>>)>,
    /// The blocks each device ran in the last sample, when it ran a weights split.
    block_ranges: Option<BlockRanges>,
}

/// The blocks each device of a weights split ran: `bounds[s]..bounds[s + 1]` on the
/// device with ordinal `ordinals[s]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockRanges {
    pub ordinals: Vec<usize>,
    pub bounds: Vec<usize>,
}

type HostWeights = Vec<Arc<dyn dinkster_hal::HostWeightOwner>>;

/// Whether a rank holds exactly the host weights `admitted` names, in any order, and so
/// adds nothing to what an admission that counted those once has to count.
fn same_backing(admitted: &HostWeights, rank: &HostWeights) -> bool {
    let within = |owners: &HostWeights, owner: &Arc<dyn dinkster_hal::HostWeightOwner>| {
        owners.iter().any(|held| Arc::ptr_eq(held, owner))
    };
    rank.iter().all(|owner| within(admitted, owner))
        && admitted.iter().all(|owner| within(rank, owner))
}

/// The owners that answer for the host weights of a group of ranks: every owner a rank
/// holds, each once, in rank order. A rank that holds a copy of its own is counted and
/// kept with the rest.
fn distinct_backing(ranks: &[&mut UniversalDiffusionRank]) -> HostWeights {
    let mut owners = HostWeights::new();
    for owner in ranks.iter().flat_map(|rank| rank.model.host_weight_owners()) {
        if !owners.iter().any(|held| Arc::ptr_eq(held, &owner)) {
            owners.push(owner);
        }
    }
    owners
}

impl UniversalMultiGpuEngine {
    pub fn spawn(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let ordinals: Vec<usize> = (0..num_gpus).collect();
        Self::spawn_on_devices(&ordinals, per_gpu_budget_bytes, ckpt_path)
    }

    pub fn spawn_on_devices(
        device_ordinals: &[usize],
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        if device_ordinals.is_empty() {
            bail!("UniversalMultiGpuEngine::spawn_on_devices requires >= 1 GPU ordinal");
        }
        let ords = device_ordinals.to_vec();
        Self::spawn_ranks(ords.len(), ckpt_path, move |rank| {
            CudaBackend::new_on_device(ords[rank], per_gpu_budget_bytes)
        })
    }

    pub fn spawn_on_backends(
        backends: Vec<Arc<CudaBackend>>,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        if !crate::distinct_gpus(&backends) {
            bail!("Parallel diffusion requires distinct GPUs of one kind");
        }
        Self::spawn_ranks(backends.len(), ckpt_path, move |rank| {
            Ok(Arc::clone(&backends[rank]))
        })
    }

    fn spawn_ranks(
        count: usize,
        ckpt_path: impl AsRef<Path>,
        backend: impl Fn(usize) -> Result<Arc<CudaBackend>> + Send + Sync + 'static,
    ) -> Result<Self> {
        let path: PathBuf = ckpt_path.as_ref().to_path_buf();
        let st_meta = SafetensorsFile::open(&path)
            .with_context(|| format!("Failed to inspect {}", path.display()))?;
        let family_kind = detect_diffusion_family(&st_meta)?;
        let share_rounding = ShareRounding::of(&st_meta, family_kind)?;
        drop(st_meta);

        let (meta_tx, meta_rx) = std::sync::mpsc::channel();
        let mut workgroup = PersistentDiffusionWorkgroup::spawn(count, move |rank| {
            let t0 = Instant::now();
            let be = backend(rank)?;
            be.bind_thread();
            let model = load_any_diffusion_model(&be, &path)?;
            if rank == 0 {
                let _ = meta_tx.send((
                    model.sequence_heads(),
                    model.media_descriptor(),
                    model.in_channels(),
                    model.out_channels(),
                    (model.secondary_channels(), model.secondary_spatial_per_t()),
                    model.context_dim(),
                    model.patch_size(),
                ));
            }
            Ok(UniversalDiffusionRank::new(
                model,
                t0.elapsed().as_secs_f64(),
            ))
        })?;
        let (
            sequence_heads,
            media_desc,
            in_channels,
            out_channels,
            secondary_per_t,
            context_dim,
            patch_size,
        ) = meta_rx.recv().context("Failed to receive Rank 0 model metadata")?;
        let host_weights = workgroup.with_ranks(|ranks| Ok(distinct_backing(ranks)))?;

        Ok(Self {
            workgroup,
            adapters: Vec::new(),
            host_weights,
            family_kind,
            sequence_heads,
            share_rounding,
            media_desc,
            in_channels,
            out_channels,
            secondary_per_t,
            context_dim,
            patch_size,
            block_cut: None,
            block_ranges: None,
        })
    }

    /// The blocks each device ran in the last `sample_f32`, when that sample ran a
    /// weights split to its end. None after a sample that failed, was cancelled or ran
    /// another way, including one that gave the split up for one device.
    pub fn block_ranges(&self) -> Option<&BlockRanges> {
        self.block_ranges.as_ref()
    }

    /// Consume the engine so a partially adapted group cannot escape a failed load.
    pub fn with_static_loras(mut self, files: Vec<(PathBuf, f32)>) -> Result<Self> {
        if files.is_empty() {
            return Ok(self);
        }
        let adapters = files.into_iter().map(|(path, strength)| {
            if !strength.is_finite() || strength == 0.0 {
                bail!("Expected a finite nonzero adapter strength");
            }
            Ok((crate::DiskSourceStamp::capture(&path)?, strength))
        }).collect::<Result<Vec<_>>>()?;
        self.adapters = adapters.clone();
        self.workgroup.broadcast_mut(move |_, rank| {
            rank.model.backend().bind_thread();
            Self::load_adapters(&mut *rank.model, &adapters)
        })?;
        // The group's owners are what its ranks hold once every load has been made.
        self.host_weights = self.workgroup.with_ranks(|ranks| Ok(distinct_backing(ranks)))?;
        Ok(self)
    }

    fn load_adapters(model: &mut dyn DiffusionModel, adapters: &[(crate::DiskSourceStamp, f32)]) -> Result<()> {
        if adapters.is_empty() {
            return Ok(());
        }
        let mut hooks = Vec::new();
        for (file, strength) in adapters {
            file.verify()?;
            let mut hook = AdapterHookSpec::new_bypass(&file.canonical_path, *strength);
            hook.force_bypass = false;
            hooks.push(hook);
        }
        model.load_static_loras(hooks)?;
        for (file, _) in adapters {
            file.verify()?;
        }
        Ok(())
    }

    /// Replicate the checkpoint and its file-backed adapters without replacing the primary.
    pub fn add_replica(&mut self, backend: Arc<CudaBackend>) -> Result<()> {
        self.add_replica_checked(backend, |_| Ok(()))
    }

    /// `add_replica` for a group whose ranks each passed `check` when they were loaded:
    /// the replica has to pass it too, with the group's adapters loaded, before it joins.
    pub(crate) fn add_replica_checked(
        &mut self,
        backend: Arc<CudaBackend>,
        check: impl Fn(&dyn DiffusionModel) -> Result<()> + Send + Sync + 'static,
    ) -> Result<()> {
        let (source, owners) = self.workgroup.with_ranks(|ranks| {
            let source = ranks[0].model.replica_source()
                .context("Cannot replicate the current model state from a checkpoint")?;
            let mut devices = vec![backend.clone()];
            for rank in ranks.iter() {
                if rank.model.replica_source() != Some(source) {
                    bail!("Diffusion ranks have different checkpoint state");
                }
                devices.push(rank.model.backend().clone());
            }
            if !crate::distinct_gpus(&devices) || devices.iter().any(|be| {
                !be.pool().maps_pages(be) || be.memory_telemetry().is_integrated
            }) {
                bail!("Adding a replica requires distinct GPUs with shared paged weights");
            }
            // A replica shares the first rank's host weights, which are counted once.
            Ok((source.clone(), ranks[0].model.host_weight_owners()))
        })?;
        let adapters = self.adapters.clone();
        self.add_rank_sharing(owners, check, move || {
            backend.bind_thread();
            source.verify()?;
            let mut model = load_any_diffusion_model(&backend, &source.canonical_path)?;
            Self::load_adapters(&mut *model, &adapters)?;
            Ok(model)
        })
    }

    /// Adds the rank `build` makes to the group once its model holds exactly the host
    /// weights `owners` and passes `check`. A model that does neither is dropped on the
    /// thread that built it, and the group keeps the ranks it had.
    fn add_rank_sharing(
        &mut self,
        owners: HostWeights,
        check: impl Fn(&dyn DiffusionModel) -> Result<()> + Send + Sync + 'static,
        build: impl Fn() -> Result<Box<dyn DiffusionModel>> + Send + Sync + 'static,
    ) -> Result<()> {
        self.workgroup.add_rank(move |_| {
            let start = Instant::now();
            let model = build()?;
            if owners.is_empty() || !same_backing(&owners, &model.host_weight_owners()) {
                bail!("Replica did not reuse the admitted checkpoint backing");
            }
            check(&*model)?;
            Ok(UniversalDiffusionRank::new(model, start.elapsed().as_secs_f64()))
        })
    }

    /// Refuses a group in which a rank holds host weights that rank zero does not. An
    /// admission made before the load counts a checkpoint's host weights once for all
    /// of its ranks, so a rank with a copy of its own holds bytes it did not count.
    pub fn ensure_one_backing(&mut self) -> Result<()> {
        self.workgroup.with_ranks(|ranks| {
            let admitted = ranks[0].model.host_weight_owners();
            for (index, rank) in ranks.iter().enumerate() {
                if !same_backing(&admitted, &rank.model.host_weight_owners()) {
                    bail!(
                        "Rank {index} holds host weights other than the admitted checkpoint \
                         backing, which no owner the admission counted answers for"
                    );
                }
            }
            Ok(())
        })
    }

    /// Runs `check` on each rank's model in rank order and stops at the first error.
    pub fn check_models(&mut self, check: impl Fn(&dyn DiffusionModel) -> Result<()>) -> Result<()> {
        self.workgroup
            .with_ranks(|ranks| ranks.iter().try_for_each(|rank| check(&*rank.model)))
    }

    /// The host weights of every rank, each owner once. Ranks that share checkpoint
    /// backing name the same owners; a rank that loaded with a copy of its own adds its.
    pub fn host_weight_owners(&self) -> &[Arc<dyn dinkster_hal::HostWeightOwner>] {
        &self.host_weights
    }

    pub fn mapped_bytes_by_rank(&mut self, bytes: &mut [usize]) -> Result<()> {
        if bytes.len() != self.world_size() {
            bail!("Expected one device counter per diffusion rank");
        }
        self.workgroup.with_ranks(|ranks| {
            for (counter, rank) in bytes.iter_mut().zip(ranks) {
                *counter = rank.model.mapped_vmm_bytes();
            }
            Ok(())
        })
    }

    pub fn park_rank(&mut self, index: usize) -> Result<usize> {
        self.workgroup.with_ranks(|ranks| {
            let rank = ranks.get_mut(index).context("Unknown diffusion rank")?;
            rank.model.backend().bind_thread();
            rank.model.park_to_host()
        })
    }

    /// Unlike checkpoint pages, each replica owns its own packed LoRA factors.
    pub fn factor_owners(&mut self, rank: usize) -> Result<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        self.workgroup.with_ranks(|ranks| {
            Ok(ranks.get(rank).context("Unknown diffusion rank")?.model.factor_owners())
        })
    }

    pub fn world_size(&self) -> usize {
        self.workgroup.world_size()
    }

    pub fn family_kind(&self) -> DiffusionFamilyKind {
        self.family_kind
    }

    pub fn media_descriptor(&self) -> &FamilyMediaDescriptor {
        &self.media_desc
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn context_dim(&self) -> usize {
        self.context_dim
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn num_resident_blocks_min(&self) -> usize {
        self.workgroup.num_resident_blocks_min()
    }

    pub fn max_load_seconds(&self) -> f64 {
        self.workgroup.max_load_seconds()
    }

    pub fn attach_adapter_hooks(&self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        let n = hooks.len();
        if n == 0 {
            self.clear_adapter_hooks()?;
            return Ok(0);
        }
        if let Err(error) = self.workgroup.broadcast_mut(move |_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.attach_adapter_hooks(hooks.clone())?;
            Ok(())
        }) {
            self.clear_adapter_hooks().with_context(|| format!("Failed to clear adapters after {error:#}"))?;
            return Err(error);
        }
        Ok(n)
    }

    pub fn clear_adapter_hooks(&self) -> Result<()> {
        self.workgroup.broadcast_mut(|_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.clear_adapter_hooks();
            Ok(())
        })
    }

    pub fn attach_control_slots(&self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        let n = slots.len();
        if n == 0 {
            self.clear_control_slots()?;
            return Ok(0);
        }
        if let Err(error) = self.workgroup.broadcast_mut(move |_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.attach_control_slots(slots.clone())?;
            Ok(())
        }) {
            self.clear_control_slots().with_context(|| format!("Failed to clear controls after {error:#}"))?;
            return Err(error);
        }
        Ok(n)
    }

    pub fn clear_control_slots(&self) -> Result<()> {
        self.workgroup.broadcast_mut(|_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.clear_control_slots();
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_step_f32(
        &self,
        mode: MultiGpuDiffusionMode,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        input: StepInput,
        step_idx: usize,
        pos_cond: &DiffusionConditioning,
        neg_cond: Option<&DiffusionConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
    ) -> Result<Vec<f32>> {
        let (primary, _) = self.eval_dual_step_f32(
            mode,
            x_f32,
            &[],
            shape,
            0,
            sigma,
            input,
            step_idx,
            pos_cond,
            neg_cond,
            cfg_scale,
            window_layers,
        )?;
        Ok(primary)
    }

    /// Evaluate both streams of a denoising step. The caller owns audio carry between steps.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_dual_step_f32(
        &self,
        mode: MultiGpuDiffusionMode,
        x_f32: &[f32],
        secondary: &[f32],
        shape: DiffusionTensorShape,
        aud_t: usize,
        sigma: f32,
        input: StepInput,
        step_idx: usize,
        pos_cond: &DiffusionConditioning,
        neg_cond: Option<&DiffusionConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (channels, spatial) = self.secondary_per_t;
        let primary_len = [shape.b, shape.c, shape.f, shape.h, shape.w]
            .into_iter()
            .try_fold(1usize, usize::checked_mul);
        if x_f32.is_empty() || primary_len != Some(x_f32.len()) {
            bail!("Primary input length does not match its latent shape");
        }
        if aud_t > 0 && (channels == 0 || spatial == 0 || matches!(input, StepInput::RawTimestep)) {
            bail!("Secondary input requires a dual-stream model and sigma");
        }
        let secondary_len = channels
            .checked_mul(spatial)
            .and_then(|n| n.checked_mul(aud_t));
        if secondary_len != Some(secondary.len()) {
            bail!("Secondary input length does not match the model and audio duration");
        }
        if mode.is_sequence() {
            bail!("Sequence splitting requires an exclusive sample_f32 call");
        }
        if mode == MultiGpuDiffusionMode::Blocks {
            bail!("A weights split requires an exclusive sample_f32 call");
        }
        let pos_rc = UniversalRankTaskCond::new(pos_cond, shape, input, false);
        let neg_rc = neg_cond.map(|nc| UniversalRankTaskCond::new(nc, shape, input, true));
        let geo = shape.to_dual_latent_geometry(self.out_channels, channels, spatial, aud_t);

        if let Some(neg) = split_guidance(
            mode,
            self.world_size(),
            cfg_scale,
            neg_rc.as_ref(),
            !window_layers.is_empty(),
        )? {
            self.workgroup.eval_step_guidance(
                cfg_scale, &pos_rc, neg, x_f32, secondary, sigma, step_idx, geo,
            )
        } else {
            let plan = Arc::new(self.window_plan(shape, aud_t, window_layers)?);
            self.workgroup.eval_step_window_parallel(
                &plan,
                cfg_scale,
                &pos_rc,
                neg_rc.as_ref(),
                x_f32,
                secondary,
                sigma,
                step_idx,
                geo,
            )
        }
    }

    fn window_plan(
        &self,
        shape: DiffusionTensorShape,
        aud_t: usize,
        layers: &[WindowPlanLayer],
    ) -> Result<CompositeWindowPlan> {
        let output = DiffusionTensorShape {
            c: self.out_channels,
            ..shape
        };
        CompositeWindowPlan::compile(
            self.media_desc.clone(),
            output.to_canonical_5d(self.family_kind),
            aud_t,
            layers.to_vec(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    /// Samples on the `granted` ranks, or on those of them the split uses, in the order
    /// they are named: the first that runs is the sample's rank zero. `on_dispatch` is told
    /// the places in `granted` of the ranks that run, in that order, their split, and why
    /// the requested split or some ranks are not used, with each device called by its
    /// ordinal, as `dk_diffusion_sampling_devices` calls it when it is given ordinals.
    ///
    /// `budgets` say what the device of each granted rank may map, in that order, for a
    /// call whose devices were chosen from those budgets: the split and the ranks are
    /// then the ones `select_ranks` chooses from them, as the caller's plan did. Without
    /// budgets every granted rank is taken to hold the model.
    pub fn sample_f32(
        &mut self,
        granted: &[usize],
        budgets: Option<RankBudgets<'_>>,
        mode: impl Into<SamplingStrategy>,
        guider: &CFGGuider<'_>,
        init_latent_f32: Vec<f32>,
        init_secondary_f32: Vec<f32>,
        shape: DiffusionTensorShape,
        aud_t: usize,
        sigmas: &[f32],
        pos_cond: &DiffusionConditioning,
        neg_cond: Option<&DiffusionConditioning>,
        window_layers: &[WindowPlanLayer],
        controls: &[ControlSlotSpec],
        mut on_dispatch: impl FnMut(&[usize], &str, &str) -> Result<()>,
    ) -> Result<GuiderSampleResult> {
        for (file, _) in &self.adapters {
            file.verify()?;
        }
        let plan = (!window_layers.is_empty())
            .then(|| self.window_plan(shape, aud_t, window_layers))
            .transpose()?;
        let strategy: SamplingStrategy = mode.into();
        let request = RankRequest {
            requested: strategy,
            sequence_heads: self.sequence_heads,
            share_rounding: self.share_rounding,
            steps: sigmas.len().saturating_sub(1),
            cfg: guider.cfg_scale,
            has_negative: neg_cond.is_some(),
            windows: plan.as_ref(),
            controlled: !controls.is_empty(),
            splits_blocks: self.family_kind.splits_blocks(),
        };
        // What the last sample left is this one's only if it runs the same split.
        let last_cut = self.block_cut.take();
        self.block_ranges = None;
        let (mut result, cut) = self.workgroup.with_active_ranks(granted, |ranks| {
            let backends: Vec<_> = ranks.iter().map(|r| r.model.backend().clone()).collect();
            // Only a control the model's sequence split does not run with stops one.
            let stops = |control| !ranks[0].model.sequence_split_takes(control);
            let request = match request.requested.mode.is_sequence() {
                true => RankRequest { controlled: controls.iter().any(stops), ..request },
                false => request,
            };
            let select = |linked: bool| {
                select_ranks(&request, ranks.len(), budgets, |a, b| {
                    linked
                        && (backends[a].kind() != dinkster_hal::BackendKind::Cuda
                            || CudaBackend::can_access_peer(
                                backends[a].device_ordinal(),
                                backends[b].device_ordinal(),
                            ))
                })
            };
            let mut selection = select(true)?;
            // Even when the driver advertises access, enabling it on these contexts can fail.
            let chosen = |selection: &RankSelection| -> Vec<_> {
                selection.devices.iter().map(|&place| backends[place].clone()).collect()
            };
            if selection.mode.is_sequence() && !CudaBackend::enable_p2p_clique(&chosen(&selection))? {
                selection = select(false)?;
            }
            let mode = selection.mode;
            let weights = mode == MultiGpuDiffusionMode::Blocks;
            // The ranks the selection chose come first, in its order, which is the order
            // they were granted in: budgets can leave out a rank before one that runs.
            let left_out = (0..ranks.len()).filter(|place| !selection.devices.contains(place));
            let order: Vec<usize> = selection.devices.iter().copied().chain(left_out).collect();
            // A device is called what its plan calls it, its ordinal. The ranks of one
            // host device share an ordinal and are told apart by their places.
            let reason = selection.reason_naming(|place| match backends[place].kind() {
                dinkster_hal::BackendKind::Cpu => place,
                _ => backends[place].device_ordinal(),
            });
            let backends: Vec<_> = order.iter().map(|&place| backends[place].clone()).collect();
            let granted: Vec<usize> = order.iter().map(|&place| granted[place]).collect();
            let mut lent: Vec<_> = ranks.iter_mut().map(|r| Some(r.model.as_mut())).collect();
            let mut models: Vec<_> =
                order.iter().map(|&place| lent[place].take().expect("a place is named once")).collect();
            if !weights {
                // The ranks of an earlier weights split hold only their own blocks.
                block_split::lift_block_windows(&mut models, selection.ranks())?;
            }
            models.truncate(selection.ranks());
            let stages = models.len();
            // A weights split is reported once a prediction has run over its cut, or
            // when it is given up: until then nothing says what the sample runs. It is
            // reported again when that no longer holds: a later prediction moved the cut
            // its shares ask for, or left a preference no cut.
            let mut told: Option<(usize, &'static str, String)> = None;
            let mut dispatch = |ranks: usize, split: &'static str, reason: String| -> Result<()> {
                let saying = (ranks, split, reason);
                if told.as_ref() != Some(&saying) {
                    on_dispatch(&order[..saying.0], saying.1, &saying.2)?;
                    told = Some(saying);
                }
                Ok(())
            };
            let mut cut: Option<Vec<usize>> = None;
            let shares = strategy.shares().map(<[u32]>::to_vec);
            let key = (granted[..stages].to_vec(), shares.clone());
            let must = strategy.required || strategy.exact.is_some_and(|count| count > 1);
            let blocks = match weights {
                true => Some(BlockRun {
                    // Required shares are the cut to run. A preference for them, and a
                    // cut by room, give way to what the devices hold.
                    exact: strategy.required && shares.is_some(),
                    shares,
                    keep: last_cut.as_ref() == Some(&key),
                    settled: Box::new(|ran: std::result::Result<BlockCut<'_>, BlockSplitRefused>| {
                        cut = ran.as_ref().ok().map(|ran| ran.bounds.to_vec());
                        match ran {
                            Ok(ran) => {
                                // The cut the shares ask for is not the one that ran.
                                let moved = ran.asked.map(|asked| {
                                    let (ran, asked) = (&ran.bounds[1..stages], &asked[1..stages]);
                                    format!("the GPUs' memory holds the weights cut at blocks {ran:?}, not at the {asked:?} the shares ask for")
                                });
                                let reasons: Vec<&str> =
                                    [reason.as_str(), moved.as_deref().unwrap_or("")].into_iter().filter(|r| !r.is_empty()).collect();
                                dispatch(stages, mode.as_str(), reasons.join("; "))
                            }
                            Err(refused) if strategy.required => {
                                bail!("Cannot run required GPU strategy {}: {refused}", mode.as_str())
                            }
                            Err(refused) if must => bail!(
                                "Requested exactly {stages} GPUs, but {} cannot run: {refused}",
                                mode.as_str()
                            ),
                            // The predictions so far are the ones one rank computes.
                            Err(refused) => dispatch(1, "single", refused.to_string()),
                        }
                    }),
                }),
                false => {
                    dispatch(stages, selection.split(plan.is_some()), reason.clone())?;
                    None
                }
            };
            // Idle replicas have no grant for this job. Scope hints and control
            // weights to the same loan as the sampler, including failed loads.
            let loaded = models.iter_mut().try_for_each(|model| -> Result<()> {
                // A weights split places each rank itself, with the blocks it is given.
                if model.is_parked() && !weights {
                    model.backend().bind_thread();
                    model.resume_on_gpu(0)?;
                }
                if !controls.is_empty() {
                    model.backend().bind_thread();
                    model.attach_control_slots(controls.to_vec())?;
                }
                Ok(())
            });
            // A sequence split notes here what its exchanges ran for a method the
            // sample names without a schedule: the method, or exact attention instead.
            let exchanged = mode.is_sequence().then(Arc::<dinkster_kernels::ExchangeRecord>::default);
            let noting = exchanged.as_ref().map(|exchanged| {
                let mut attention = dinkster_nn::current_attention_step_context();
                attention.exchanged = Some(exchanged.clone());
                attention.install()
            });
            let output = loaded.and_then(|()| sample_gang(
                &mut models,
                mode,
                blocks,
                guider,
                init_latent_f32,
                init_secondary_f32,
                shape,
                aud_t,
                sigmas,
                pos_cond,
                neg_cond,
                window_layers,
            ));
            drop(noting);
            let exchanged = exchanged.map(|exchanged| exchanged.said()).unwrap_or_default();
            if !controls.is_empty() {
                for model in models {
                    model.backend().bind_thread();
                    model.clear_control_slots();
                }
            }
            // Only the passes know what attention ran, so a sample that names a method
            // reports its dispatch once more when they have run.
            if output.is_ok() && !exchanged.is_empty() {
                let said = std::iter::once(reason.clone()).filter(|reason| !reason.is_empty());
                let reasons: Vec<String> = said.chain(exchanged).collect();
                dispatch(stages, selection.split(plan.is_some()), reasons.join("; "))?;
            }
            let ordinals = backends[..stages].iter().map(|backend| backend.device_ordinal());
            let ranges = cut.map(|bounds| (key, BlockRanges { ordinals: ordinals.collect(), bounds }));
            Ok((output?, ranges))
        })?;
        if let Some((key, ranges)) = cut {
            self.block_cut = Some(key);
            self.block_ranges = Some(ranges);
        }
        result.load_s = self.max_load_seconds();
        Ok(result)
    }
}

/// Multi-GPU gang sampling directly across `P` borrowed per-device `DiffusionModel` instances
/// leased from per-GPU daemon caches (`0` duplicate VRAM across mixed single-GPU and multi-GPU workflows).
#[allow(clippy::too_many_arguments)]
pub fn sample_diffusion_gang_borrowed_f32(
    ranks: &mut [&mut dyn DiffusionModel],
    mode: MultiGpuDiffusionMode,
    guider_template: &CFGGuider<'_>,
    init_latent_f32: Vec<f32>,
    init_secondary_f32: Vec<f32>,
    shape: DiffusionTensorShape,
    aud_t: usize,
    sigmas: &[f32],
    pos_cond: &DiffusionConditioning,
    neg_cond: Option<&DiffusionConditioning>,
    window_layers: &[WindowPlanLayer],
) -> Result<GuiderSampleResult> {
    if mode == MultiGpuDiffusionMode::Blocks {
        // The engine keeps a split's cut for its next sample and gives its ranks their
        // other blocks back; borrowed models have no one to do that.
        bail!("A sample over borrowed models cannot run a weights split");
    }
    sample_gang(
        ranks,
        mode,
        None,
        guider_template,
        init_latent_f32,
        init_secondary_f32,
        shape,
        aud_t,
        sigmas,
        pos_cond,
        neg_cond,
        window_layers,
    )
}

/// `sample_diffusion_gang_borrowed_f32`. `blocks` is what a weights split is asked to
/// run and whom it tells.
#[allow(clippy::too_many_arguments)]
fn sample_gang(
    ranks: &mut [&mut dyn DiffusionModel],
    mode: MultiGpuDiffusionMode,
    blocks: Option<BlockRun<'_>>,
    guider_template: &CFGGuider<'_>,
    init_latent_f32: Vec<f32>,
    init_secondary_f32: Vec<f32>,
    shape: DiffusionTensorShape,
    aud_t: usize,
    sigmas: &[f32],
    pos_cond: &DiffusionConditioning,
    neg_cond: Option<&DiffusionConditioning>,
    window_layers: &[WindowPlanLayer],
) -> Result<GuiderSampleResult> {
    if ranks.is_empty() {
        bail!("sample_diffusion_gang_borrowed_f32 requires >= 1 leased GPU model");
    }
    struct SamplingRanks<'a, 'm>(&'a mut [&'m mut dyn DiffusionModel]);
    impl Drop for SamplingRanks<'_, '_> {
        fn drop(&mut self) {
            for rank in self.0.iter_mut() {
                rank.leave_workspace_idle();
            }
        }
    }
    let sampling = SamplingRanks(ranks);
    let ranks = &mut *sampling.0;
    let Some(negative) = split_guidance(
        mode,
        ranks.len(),
        guider_template.cfg_scale,
        neg_cond,
        !window_layers.is_empty(),
    )?
    else {
        let (first, peers) = ranks.split_first_mut().unwrap();
        return sample_with_ranks(
            *first,
            peers,
            mode,
            blocks,
            guider_template,
            init_latent_f32,
            init_secondary_f32,
            shape,
            aud_t,
            sigmas,
            pos_cond,
            neg_cond,
            window_layers,
        );
    };
    if sigmas.len() < 2 {
        bail!("sigmas schedule requires at least 2 entries");
    }

    let substeps = guider_template.substep_sigmas(sigmas);
    for r in ranks.iter_mut() {
        r.set_active_sample_sigmas(sigmas, &substeps);
    }

    let eff_aud_t = if init_secondary_f32.is_empty() {
        0
    } else {
        aud_t
    };
    let out_channels = ranks[0].out_channels();
    let sec_channels = ranks[0].secondary_channels();
    let sec_spatial = ranks[0].secondary_spatial_per_t();
    let num_res_min = ranks
        .iter()
        .map(|r| r.num_resident_blocks())
        .min()
        .unwrap_or(0);

    let geo = shape.to_dual_latent_geometry(out_channels, sec_channels, sec_spatial, eff_aud_t);
    let max_sigma = sigmas[0];
    let cfg_scale = guider_template.cfg_scale;

    let tagged_neg = negative.clone().as_uncond_lane(true);

    struct BorrowedGangModel<'r, 'm, 'c> {
        ranks: &'r mut [&'m mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
        aud_t: usize,
        max_sigma: f32,
        cfg_scale: f32,
        pos_cond: &'c DiffusionConditioning,
        neg_cond: &'c DiffusionConditioning,
        num_res_min: usize,
    }

    impl<'r, 'm, 'c> DiffusionVelocityModel for BorrowedGangModel<'r, 'm, 'c> {
        type Cond<'a> = ();

        fn num_resident_blocks(&self) -> usize {
            self.num_res_min
        }

        fn load_seconds(&self) -> f64 {
            0.0
        }

        fn forward_step_velocity(
            &mut self,
            x_primary: &[f32],
            x_secondary: &[f32],
            sigma: f32,
            _step_idx: usize,
            _cond: &Self::Cond<'_>,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let shape = self.shape;
            let aud_t = self.aud_t;
            let max_sigma = self.max_sigma;
            let pos_c = self.pos_cond;
            let neg_ref = self.neg_cond;
            let cfg_w = self.cfg_scale;
            let attn_ctx = dinkster_nn::current_attention_step_context();

            let (first, rest) = self.ranks.split_at_mut(1);
            let r_pos: &mut dyn DiffusionModel = first[0];
            let r_neg: &mut dyn DiffusionModel = rest[0];

            let (res_pos, res_neg) = std::thread::scope(|s| {
                let positive_ctx = attn_ctx.clone();
                let h_pos = s.spawn(dinkster_hal::inherit_cancel_probe(move || {
                    let _attn_guard = positive_ctx.install();
                    r_pos.backend().bind_thread();
                    let _ =
                        r_pos.update_hook_step_scales(sigma, max_sigma, shape.b.max(1), None)?;
                    r_pos.update_control_step(
                        sigma,
                        max_sigma,
                        None,
                        Some(shape.f.max(1)),
                        None,
                        (0.0, 1.0),
                        (0.0, 1.0),
                    )?;
                    r_pos.eval_dual_velocity_host_f32(
                        x_primary,
                        x_secondary,
                        shape,
                        aud_t,
                        sigma,
                        pos_c,
                        (0.0, 0.0),
                        None,
                    )
                }));
                let h_neg = s.spawn(dinkster_hal::inherit_cancel_probe(move || {
                    let _attn_guard = attn_ctx.install();
                    r_neg.backend().bind_thread();
                    let ovr = if shape.b == 1 {
                        Some([0.0f32, 1.0f32])
                    } else {
                        None
                    };
                    if let Some(ref o) = ovr {
                        let _ = r_neg.update_hook_step_scales(sigma, max_sigma, 2, Some(o))?;
                    } else {
                        let _ = r_neg.update_hook_step_scales(
                            sigma,
                            max_sigma,
                            shape.b.max(1),
                            None,
                        )?;
                    }
                    r_neg.update_control_step(
                        sigma,
                        max_sigma,
                        None,
                        Some(shape.f.max(1)),
                        None,
                        (0.0, 1.0),
                        (0.0, 1.0),
                    )?;
                    r_neg.eval_dual_velocity_host_f32(
                        x_primary,
                        x_secondary,
                        shape,
                        aud_t,
                        sigma,
                        neg_ref,
                        (0.0, 0.0),
                        None,
                    )
                }));
                let p = h_pos
                    .join()
                    .map_err(|_| anyhow::anyhow!("Guidance rank 0 thread panicked"))?;
                let n = h_neg
                    .join()
                    .map_err(|_| anyhow::anyhow!("Guidance rank 1 thread panicked"))?;
                Ok::<_, anyhow::Error>((p?, n?))
            })?;

            let ((mut vp, mut vs), (un_p, un_s)) = (res_pos, res_neg);
            for (c, &u) in vp.iter_mut().zip(un_p.iter()) {
                *c = u + cfg_w * (*c - u);
            }
            for (c, &u) in vs.iter_mut().zip(un_s.iter()) {
                *c = u + cfg_w * (*c - u);
            }
            Ok((vp, vs))
        }
    }

    let mut precombined = guider_template.clone_with_cfg_scale(1.0);
    precombined.secondary_mapping = ranks[0].secondary_stream_mapping(eff_aud_t);
    if (precombined.cache_shift_hint - 1.0).abs() < 1e-6 {
        precombined.cache_shift_hint = ranks[0].default_cache_shift_hint();
    }
    let mut gang_model = BorrowedGangModel {
        ranks,
        shape,
        aud_t: eff_aud_t,
        max_sigma,
        cfg_scale,
        pos_cond,
        neg_cond: &tagged_neg,
        num_res_min,
    };
    precombined.sample_from_state(
        &mut gang_model,
        &(),
        None,
        init_latent_f32,
        init_secondary_f32,
        sigmas,
        &geo,
        0,
        None,
    )
}

pub(super) struct WindowRanks<'a, E> {
    pub workers: Vec<E>,
    pub plan: &'a CompositeWindowPlan,
    pub sec_outer: usize,
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
}

impl<E: dinkster_samplers::WindowedVelocityEvaluator + Send>
    dinkster_samplers::WindowedVelocityEvaluator for WindowRanks<'_, E>
{
    fn num_resident_blocks(&self) -> usize {
        self.workers
            .iter()
            .map(|w| w.num_resident_blocks())
            .min()
            .unwrap()
    }
    fn load_seconds(&self) -> f64 {
        0.0
    }
    fn has_negative_cond(&self) -> bool {
        self.workers[0].has_negative_cond()
    }

    fn forward_window_velocity(
        &mut self,
        video: &[f32],
        audio: &[f32],
        sigma: f32,
        step: usize,
        negative: bool,
        window: &JointWindow,
        carry: Option<&dinkster_samplers::SequentialWindowCarry<'_>>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // Warmup windows depend on the preceding window's result.
        self.workers[0].forward_window_velocity(video, audio, sigma, step, negative, window, carry)
    }

    fn forward_joint_windows_override(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        negative: bool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let attn_ctx = dinkster_nn::current_attention_step_context();
        let windows = self.plan.windows_for_step(step_idx)?;
        let num_wins = windows.len();
        let p_ranks = self.workers.len();
        let plan_ref = self.plan;
        let sec_outer = self.sec_outer;
        let cancel = self.cancel;

        let rank_batches: Vec<Vec<(usize, Vec<f32>, Vec<f32>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(p_ranks);
            for (r_idx, worker) in self.workers.iter_mut().take(num_wins).enumerate() {
                let win_ref = &windows;
                let attn_ctx = attn_ctx.clone();
                handles.push(
                    s.spawn(dinkster_hal::inherit_cancel_probe(move || {
                        let _attn_guard = attn_ctx.install();
                        let mut outs = Vec::new();
                        for (wi, jw) in win_ref.iter().enumerate().skip(r_idx).step_by(p_ranks) {
                            if cancel
                                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
                            {
                                return Err(dinkster_hal::RequestCancelledError.into());
                            }
                            let sub_p = plan_ref.gather_cpu_f32(x_primary, jw)?;
                            let sub_s =
                                if plan_ref.secondary_t_extent > 0 && !x_secondary.is_empty() {
                                    plan_ref.gather_secondary_cpu_f32(x_secondary, sec_outer, jw)?
                                } else {
                                    Vec::new()
                                };
                            let (vp, vs) = worker.forward_window_velocity(
                                &sub_p, &sub_s, sigma, step_idx, negative, jw, None,
                            )?;
                            outs.push((wi, vp, vs));
                        }
                        Ok::<_, anyhow::Error>(outs)
                    })),
                );
            }
            let mut gathered = Vec::with_capacity(handles.len());
            for (ri, h) in handles.into_iter().enumerate() {
                let batch = h
                    .join()
                    .map_err(|_| anyhow::anyhow!("Window rank {ri} thread panicked"))??;
                gathered.push(batch);
            }
            Ok::<_, anyhow::Error>(gathered)
        })?;

        let mut p_slots: Vec<Vec<f32>> = vec![Vec::new(); num_wins];
        let mut s_slots: Vec<Vec<f32>> = vec![Vec::new(); num_wins];
        for batch in rank_batches {
            for (wi, vp, vs) in batch {
                p_slots[wi] = vp;
                s_slots[wi] = vs;
            }
        }
        let p_refs: Vec<&[f32]> = p_slots.iter().map(|v| v.as_slice()).collect();
        let fused_p = self.plan.fuse_cpu_f32(&windows, &p_refs)?;
        let fused_s = if self.plan.secondary_t_extent > 0 && !x_secondary.is_empty() {
            let s_refs: Vec<&[f32]> = s_slots.iter().map(|v| v.as_slice()).collect();
            self.plan
                .fuse_secondary_cpu_f32(self.sec_outer, &windows, &s_refs)?
        } else {
            Vec::new()
        };
        Ok(Some((fused_p, fused_s)))
    }
}
