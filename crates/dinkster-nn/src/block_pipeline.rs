//! One forward of a model whose blocks are split over devices in order: each device runs
//! consecutive blocks on the hidden state the device before it produced.
//!
//! Every device holds the model as it would hold it alone, over one host copy of the
//! weights. Its block window (`BlockStreamer::set_block_window`) names the blocks it
//! places and runs, so no pass can run a block the device does not hold. A family's
//! forward takes a `BlockSpan` that says how the pass begins and ends: the first stage
//! embeds its inputs, a later one receives hidden state instead, and all but the last hand
//! theirs on in place of the final layer. `run_block_pipeline` drives the stages and
//! copies the hidden state between them.

use anyhow::{bail, Result};
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::CudaBackend;
use std::ffi::c_void;
use std::sync::Arc;

/// A block window whose blocks the memory a device gives cannot hold whole. The caller
/// lifts the window and runs the model on one device, or chooses other windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockWindowDoesNotFit {
    pub start: usize,
    pub end: usize,
    pub needed_bytes: usize,
    pub available_bytes: usize,
}

impl std::fmt::Display for BlockWindowDoesNotFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "blocks {}..{} need {} MiB on the device whole and {} MiB is available",
            self.start,
            self.end,
            self.needed_bytes.div_ceil(1 << 20),
            self.available_bytes >> 20
        )
    }
}

impl std::error::Error for BlockWindowDoesNotFit {}

/// Memory of a stage's backend that holds hidden state where one stage ends and the next
/// begins. It names the memory and does not own it: nothing here says how long the memory
/// lives or who else uses it. `run_block_pipeline` copies between the buffers it is given,
/// and its safety contract says what its caller answers for.
#[derive(Debug, Clone, Copy)]
pub struct CarriedBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

/// Called by a forward with the buffers of its hidden state and the backend they are on.
pub type HandOver<'a> = dyn FnMut(&Arc<CudaBackend>, &[CarriedBuf]) -> Result<()> + 'a;

/// How a forward over a model's block window begins and ends. The default is the whole
/// forward: it embeds its inputs and applies the final layer.
#[derive(Default)]
pub struct BlockSpan<'a> {
    /// Fills the hidden state from the stage before, in place of embedding the inputs.
    pub receive: Option<&'a mut HandOver<'a>>,
    /// Takes the hidden state for the next stage, in place of the final layer. The
    /// buffers stay as they are until the stage is told it may go idle.
    pub hand_on: Option<&'a mut HandOver<'a>>,
}

impl BlockSpan<'_> {
    pub fn whole() -> Self {
        Self::default()
    }

    /// Whether the forward embeds its inputs.
    pub fn is_first(&self) -> bool {
        self.receive.is_none()
    }

    /// Whether the forward applies the final layer and returns the prediction.
    pub fn is_last(&self) -> bool {
        self.hand_on.is_none()
    }

    /// The blocks a forward of a model limited to `window` of its `total` blocks runs:
    /// all of them without a window. Fails unless the forward takes hidden state exactly
    /// when they do not start at block 0 and hands it on exactly when they do not end at
    /// the last block.
    pub fn blocks(&self, window: Option<std::ops::Range<usize>>, total: usize) -> Result<std::ops::Range<usize>> {
        let blocks = window.unwrap_or(0..total);
        if self.is_first() != (blocks.start == 0) || self.is_last() != (blocks.end == total) {
            bail!(
                "a forward over blocks {}..{} of {total} must take hidden state exactly when it does not start at block 0 and hand it on exactly when it does not end at the last block",
                blocks.start,
                blocks.end
            );
        }
        Ok(blocks)
    }
}

/// How hidden state crosses from one stage's device to the next.
pub enum StageLink {
    /// Through a clique over the stages' backends in stage order: directly between devices
    /// with peer access, through page-locked host memory without it.
    Clique(Arc<MultiGpuCommClique>),
    /// Through host memory, with nothing set up between the devices.
    Host,
}

impl StageLink {
    fn clique(&self) -> Option<&MultiGpuCommClique> {
        match self {
            Self::Clique(clique) => Some(clique),
            Self::Host => None,
        }
    }
}

/// Runs one forward over `backends.len()` stages in order. `run_stage(s, span)` runs stage
/// `s`'s forward with `span` and returns the prediction on the last stage; `stage_idle(s)`
/// is called once the next stage holds stage `s`'s hidden state, or the pass has failed.
///
/// A stage that fails ends the pass with its error and nothing is retried here: the stages
/// before it have run and are told they may go idle.
///
/// # Safety
///
/// The pass copies between the memory that the `CarriedBuf`s name, with nothing to check
/// them against but the backend they are given with. The caller answers for every buffer
/// that `run_stage(s, span)` lets reach `span.hand_on` and `span.receive`:
///
/// - It is memory of `backends[s]`, where that backend computes (device memory, or host
///   memory for a backend that computes there), allocated for all of its `bytes`.
/// - A buffer given to `span.hand_on` holds the stage's finished hidden state, and stays
///   allocated and is not written from that call until `stage_idle(s)` is called.
/// - A buffer given to `span.receive` may be written for the length of that call, and
///   overlaps no other buffer of the pass and nothing else read or written meanwhile.
///
/// A model forward that takes a `BlockSpan` keeps this when `run_stage(s, span)` gives it
/// the span, as it is or wrapped without changing the buffers, on a model whose backend is
/// `backends[s]`, and nothing before `stage_idle(s)` lets that model's workspace go or
/// starts another pass on it. The pass refuses a hand-over made with another backend, a
/// null buffer, or buffers whose sizes differ between the two stages; it cannot see the
/// rest.
pub unsafe fn run_block_pipeline<Out>(
    backends: &[Arc<CudaBackend>],
    link: &StageLink,
    mut run_stage: impl FnMut(usize, BlockSpan<'_>) -> Result<Option<Out>>,
    mut stage_idle: impl FnMut(usize),
) -> Result<Out> {
    let stages = backends.len();
    if stages == 0 {
        bail!("a block pipeline needs at least one stage");
    }
    if let StageLink::Clique(clique) = link {
        let same = clique.world_size() == stages
            && clique.backends().iter().zip(backends).all(|(a, b)| Arc::ptr_eq(a, b));
        if !same {
            bail!("the clique of a block pipeline is not over its stages' backends in order");
        }
    }
    let mut carried: Vec<CarriedBuf> = Vec::new();
    for s in 0..stages {
        backends[s].bind_thread();
        let mut handed: Vec<CarriedBuf> = Vec::new();
        let result = {
            let from = &carried;
            let mut receive = |dst_be: &Arc<CudaBackend>, dst: &[CarriedBuf]| -> Result<()> {
                if !Arc::ptr_eq(dst_be, &backends[s]) {
                    bail!("stage {s} of a block pipeline ran on a backend other than its own");
                }
                if dst.iter().any(|d| d.ptr.is_null()) {
                    bail!("stage {s} of a block pipeline takes hidden state into a null buffer");
                }
                if dst.len() != from.len()
                    || dst.iter().zip(from).any(|(d, f)| d.bytes != f.bytes)
                {
                    bail!(
                        "stage {s} takes hidden state of {:?} bytes and stage {} handed on {:?}",
                        dst.iter().map(|d| d.bytes).collect::<Vec<_>>(),
                        s - 1,
                        from.iter().map(|f| f.bytes).collect::<Vec<_>>()
                    );
                }
                for (d, f) in dst.iter().zip(from) {
                    unsafe {
                        crate::copy_between_stages(
                            link.clique(),
                            false,
                            s,
                            dst_be,
                            d.ptr,
                            s - 1,
                            &backends[s - 1],
                            f.ptr as *const c_void,
                            f.bytes,
                        )?;
                    }
                }
                // The source stage may go idle once this returns.
                dst_be.bind_thread();
                dst_be.sync_compute()
            };
            let mut hand_on = |src_be: &Arc<CudaBackend>, src: &[CarriedBuf]| -> Result<()> {
                if !Arc::ptr_eq(src_be, &backends[s]) {
                    bail!("stage {s} of a block pipeline ran on a backend other than its own");
                }
                if src.iter().any(|f| f.ptr.is_null() || f.bytes == 0) {
                    bail!("stage {s} of a block pipeline handed on a null or empty buffer");
                }
                handed = src.to_vec();
                Ok(())
            };
            run_stage(
                s,
                BlockSpan {
                    receive: if s > 0 { Some(&mut receive) } else { None },
                    hand_on: if s + 1 < stages { Some(&mut hand_on) } else { None },
                },
            )
        };
        if s > 0 {
            stage_idle(s - 1);
        }
        match result {
            Err(error) => {
                stage_idle(s);
                return Err(error);
            }
            Ok(Some(out)) if s + 1 == stages => {
                stage_idle(s);
                return Ok(out);
            }
            Ok(None) if s + 1 < stages => {
                if handed.is_empty() {
                    stage_idle(s);
                    bail!("stage {s} of a block pipeline handed on no hidden state");
                }
                carried = handed;
            }
            Ok(_) => {
                stage_idle(s);
                bail!("stage {s} of {stages} did not end as its place in the block pipeline requires");
            }
        }
    }
    unreachable!()
}

/// Where to cut a model's blocks so that each stage's blocks fit the device memory it has
/// for them: `bounds[s]..bounds[s + 1]` are stage `s`'s blocks. `block_bytes` is what each
/// block takes resident whole and `room[s]` what stage `s` can give its blocks, beside its
/// workspace and the weights every stage holds. Any number of stages; every stage gets at
/// least one block.
///
/// Without `shares` the blocks are shared in proportion to the room, so that each device
/// keeps slack: a stage ends at the last block within its share of the bytes, or, where no
/// cut there leaves the later stages blocks they can hold, at the nearest block that does.
/// `previous` is then kept when it still fits, because moving a cut reads the moved blocks
/// again on both devices; a `previous` that is not a cut of these blocks over these stages
/// is ignored.
///
/// `shares` asks for the bytes in those proportions instead, one positive share for each
/// stage: a stage ends at the block nearest its share among the cuts that fit, so the
/// ranges differ from the shares where a block boundary or a device's room makes them.
/// `previous` is not consulted.
///
/// `None` exactly when no cut fits, or when `shares` are not one positive share a stage.
pub fn plan_block_cut(
    block_bytes: &[usize],
    room: &[usize],
    shares: Option<&[u32]>,
    previous: Option<&[usize]>,
) -> Option<Vec<usize>> {
    let (blocks, stages) = (block_bytes.len(), room.len());
    if stages == 0 || blocks < stages {
        return None;
    }
    if shares.is_some_and(|shares| shares.len() != stages || shares.contains(&0)) {
        return None;
    }
    // `bytes_to[e]` is what blocks `0..e` take together.
    let mut bytes_to = vec![0u128; blocks + 1];
    for (i, &bytes) in block_bytes.iter().enumerate() {
        bytes_to[i + 1] = bytes_to[i] + bytes as u128;
    }
    let holds = |s: usize, start: usize, end: usize| bytes_to[end] - bytes_to[start] <= room[s] as u128;
    let fits = |bounds: &[usize]| {
        bounds.len() == stages + 1
            && bounds[0] == 0
            && bounds[stages] == blocks
            && bounds.windows(2).all(|pair| pair[0] < pair[1])
            && (0..stages).all(|s| holds(s, bounds[s], bounds[s + 1]))
    };
    if let Some(previous) = previous.filter(|p| shares.is_none() && fits(p)) {
        return Some(previous.to_vec());
    }
    // `can[s][start]`: stages `s..` can hold blocks `start..`, one block or more each.
    let mut can = vec![vec![false; blocks + 1]; stages + 1];
    can[stages][blocks] = true;
    for s in (0..stages).rev() {
        for start in 0..blocks {
            can[s][start] = (start + 1..=blocks)
                .take_while(|&end| holds(s, start, end))
                .any(|end| can[s + 1][end]);
        }
    }
    if !can[0][0] {
        return None;
    }
    let total = bytes_to[blocks];
    // What each stage weighs in the sharing: its requested share, or its room.
    let weight = |s: usize| shares.map_or(room[s] as u128, |shares| shares[s] as u128);
    let all_weight: u128 = (0..stages).map(weight).sum();
    let mut bounds = vec![0usize; stages + 1];
    let mut weight_so_far = 0u128;
    for s in 0..stages {
        let start = bounds[s];
        weight_so_far += weight(s);
        // What the stages so far hold when the bytes are shared by weight. The share is
        // only a preference among cuts that fit: where the product is past what the
        // arithmetic holds, the first cut that fits is taken.
        let share = total.checked_mul(weight_so_far).map(|product| product / all_weight.max(1));
        let mut ends = (start + 1..=blocks)
            .take_while(|&end| holds(s, start, end))
            .filter(|&end| can[s + 1][end]);
        let first = ends.next()?;
        bounds[s + 1] = match share {
            // The nearest cut to a requested share, the earlier of two equally near.
            Some(share) if shares.is_some() => std::iter::once(first)
                .chain(ends)
                .min_by_key(|&end| bytes_to[end].abs_diff(share))
                .unwrap_or(first),
            Some(share) if bytes_to[first] <= share => {
                ends.take_while(|&end| bytes_to[end] <= share).last().unwrap_or(first)
            }
            _ => first,
        };
    }
    Some(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_takes_and_hands_on_hidden_state_exactly_where_its_blocks_begin_and_end() {
        let mut carry = |_: &Arc<CudaBackend>, _: &[CarriedBuf]| Ok(());
        let mut other = |_: &Arc<CudaBackend>, _: &[CarriedBuf]| Ok(());
        assert_eq!(BlockSpan::whole().blocks(None, 8).unwrap(), 0..8);
        let first = BlockSpan { receive: None, hand_on: Some(&mut carry) };
        assert_eq!(first.blocks(Some(0..3), 8).unwrap(), 0..3);
        // A first stage that hands nothing on would return a prediction from 3 blocks.
        assert!(BlockSpan::whole().blocks(Some(0..3), 8).is_err());
        let middle = BlockSpan { receive: Some(&mut carry), hand_on: Some(&mut other) };
        assert_eq!(middle.blocks(Some(3..5), 8).unwrap(), 3..5);
        assert!(middle.blocks(Some(3..8), 8).is_err());
        assert!(middle.blocks(None, 8).is_err());
        let last = BlockSpan { receive: Some(&mut carry), hand_on: None };
        assert_eq!(last.blocks(Some(5..8), 8).unwrap(), 5..8);
        assert!(last.blocks(Some(0..8), 8).is_err());
    }

    #[test]
    fn cuts_follow_the_room_and_a_cut_that_still_fits_is_kept() {
        let blocks = [10usize; 10];
        // Equal rooms cut in the middle; unequal rooms move the cut toward the larger.
        assert_eq!(plan_block_cut(&blocks, &[60, 60], None, None), Some(vec![0, 5, 10]));
        assert_eq!(plan_block_cut(&blocks, &[80, 40], None, None), Some(vec![0, 6, 10]));
        assert_eq!(plan_block_cut(&blocks, &[30, 90], None, None), Some(vec![0, 2, 10]));
        // A previous cut stays while both sides fit, and moves when one no longer does.
        assert_eq!(
            plan_block_cut(&blocks, &[80, 40], None, Some(&[0, 7, 10])),
            Some(vec![0, 7, 10])
        );
        assert_eq!(
            plan_block_cut(&blocks, &[60, 60], None, Some(&[0, 7, 10])),
            Some(vec![0, 5, 10])
        );
        // Rooms that together cannot hold the model, or one too small for a block.
        assert_eq!(plan_block_cut(&blocks, &[40, 50], None, None), None);
        assert_eq!(plan_block_cut(&blocks, &[5, 200], None, None), None);
        // One stage is the whole model when it fits.
        assert_eq!(plan_block_cut(&blocks, &[100], None, None), Some(vec![0, 10]));
        assert_eq!(plan_block_cut(&blocks, &[99], None, None), None);
    }

    #[test]
    fn blocks_of_unequal_size_are_cut_where_each_side_fits() {
        // Flux has large double blocks before small single ones.
        let blocks = [30usize, 30, 30, 10, 10, 10, 10, 10, 10];
        let total: usize = blocks.iter().sum();
        assert_eq!(total, 150);
        // The share by bytes would put the cut inside the third block; it cannot fit there.
        let bounds = plan_block_cut(&blocks, &[70, 100], None, None).unwrap();
        assert_eq!(bounds, vec![0, 2, 9]);
        let bounds = plan_block_cut(&blocks, &[100, 60], None, None).unwrap();
        assert_eq!(bounds, vec![0, 3, 9]);
        assert!(blocks[bounds[1]..].iter().sum::<usize>() <= 60);
    }

    #[test]
    fn a_cut_that_needs_a_stage_to_take_less_than_its_room_is_found() {
        // Stage 0 has room for two blocks, and stage 1 holds a block only when stage 0
        // takes one: the large block must start stage 2.
        assert_eq!(plan_block_cut(&[1, 1, 5, 1], &[4, 1, 6], None, None), Some(vec![0, 1, 2, 4]));
        // More stages than a device pair, with rooms far larger than any sum of blocks.
        let blocks = [3usize, 3, 3, 3, 3, 3, 3, 3];
        assert_eq!(
            plan_block_cut(&blocks, &[usize::MAX; 4], None, None),
            Some(vec![0, 2, 4, 6, 8])
        );
        assert_eq!(plan_block_cut(&blocks, &[6, 3, 9, 6], None, None), Some(vec![0, 2, 3, 6, 8]));
    }

    #[test]
    fn blocks_and_rooms_of_the_largest_size_are_cut_without_overflow() {
        // The proportional share of these is past 128 bits; a cut that fits is still found.
        assert_eq!(
            plan_block_cut(&[usize::MAX; 2], &[usize::MAX; 2], None, None),
            Some(vec![0, 1, 2])
        );
        assert_eq!(
            plan_block_cut(&[usize::MAX; 3], &[usize::MAX; 2], None, None),
            None
        );
        assert_eq!(
            plan_block_cut(&[usize::MAX, 1, usize::MAX - 1], &[usize::MAX; 2], None, None),
            Some(vec![0, 1, 3])
        );
    }

    #[test]
    fn requested_shares_cut_at_the_nearest_block_that_fits() {
        let blocks = [10usize; 12];
        let roomy = [usize::MAX; 2];
        // Two parts to one of twelve equal blocks, either way round.
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[2, 1]), None), Some(vec![0, 8, 12]));
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[1, 2]), None), Some(vec![0, 4, 12]));
        // A share between two blocks takes the nearer, and the earlier of two equally near.
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[3, 2]), None), Some(vec![0, 7, 12]));
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[1, 1]), Some(&[0, 9, 12])), Some(vec![0, 6, 12]));
        assert_eq!(plan_block_cut(&blocks[..5], &roomy, Some(&[1, 1]), None), Some(vec![0, 2, 5]));
        // Room that cannot hold a share moves the cut to the nearest one it can hold.
        assert_eq!(plan_block_cut(&blocks, &[50, 200], Some(&[2, 1]), None), Some(vec![0, 5, 12]));
        assert_eq!(plan_block_cut(&blocks, &[200, 30], Some(&[1, 2]), None), Some(vec![0, 9, 12]));
        assert_eq!(plan_block_cut(&blocks, &[50, 60], Some(&[1, 1]), None), None);
        // Three stages, and a share so small that its stage still gets one block.
        assert_eq!(
            plan_block_cut(&blocks, &[usize::MAX; 3], Some(&[1, 2, 1]), None),
            Some(vec![0, 3, 9, 12])
        );
        assert_eq!(
            plan_block_cut(&blocks, &[usize::MAX; 3], Some(&[1, 1000, 1]), None),
            Some(vec![0, 1, 11, 12])
        );
        // Shares are one positive share for each stage.
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[1, 0]), None), None);
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[1, 1, 1]), None), None);
        assert_eq!(plan_block_cut(&blocks, &roomy, Some(&[u32::MAX, u32::MAX]), None), Some(vec![0, 6, 12]));
    }

    #[test]
    fn a_previous_cut_that_is_not_a_cut_of_these_blocks_is_ignored() {
        let blocks = [10usize; 10];
        let chosen = Some(vec![0, 5, 10]);
        for previous in [
            &[][..],
            &[0][..],
            &[0, 10][..],
            &[0, 99, 10][..],
            &[0, 5, 99][..],
            &[5, 5, 10][..],
            &[0, 7, 3, 10][..],
            &[0, 0, 10][..],
            &[0, 10, 10][..],
            &[1, 5, 10][..],
        ] {
            assert_eq!(plan_block_cut(&blocks, &[60, 60], None, Some(previous)), chosen, "{previous:?}");
        }
    }

    /// Every cut of `blocks` blocks over `stages` stages, by trying each.
    fn every_cut(blocks: usize, stages: usize) -> Vec<Vec<usize>> {
        fn extend(cut: &mut Vec<usize>, blocks: usize, left: usize, out: &mut Vec<Vec<usize>>) {
            let start = *cut.last().unwrap();
            if left == 1 {
                if start < blocks {
                    cut.push(blocks);
                    out.push(cut.clone());
                    cut.pop();
                }
                return;
            }
            for end in start + 1..blocks {
                cut.push(end);
                extend(cut, blocks, left - 1, out);
                cut.pop();
            }
        }
        let mut out = Vec::new();
        extend(&mut vec![0], blocks, stages, &mut out);
        out
    }

    #[test]
    fn a_cut_is_found_exactly_when_one_fits_and_it_fits() {
        let sizes = [1usize, 2, 5];
        let rooms = [1usize, 2, 4, 6, 9];
        let mut checked = 0usize;
        for blocks in 1..=5usize {
            for code in 0..sizes.len().pow(blocks as u32) {
                let block_bytes: Vec<usize> =
                    (0..blocks).map(|i| sizes[code / sizes.len().pow(i as u32) % sizes.len()]).collect();
                for stages in 1..=3usize {
                    for room_code in 0..rooms.len().pow(stages as u32) {
                        let room: Vec<usize> = (0..stages)
                            .map(|s| rooms[room_code / rooms.len().pow(s as u32) % rooms.len()])
                            .collect();
                        let cut_fits = |cut: &Vec<usize>| {
                            (0..stages).all(|s| block_bytes[cut[s]..cut[s + 1]].iter().sum::<usize>() <= room[s])
                        };
                        let some_fits = every_cut(blocks, stages).iter().any(cut_fits);
                        let chosen = plan_block_cut(&block_bytes, &room, None, None);
                        assert_eq!(chosen.is_some(), some_fits, "{block_bytes:?} in {room:?}");
                        if let Some(cut) = chosen {
                            assert!(
                                cut.len() == stages + 1
                                    && cut[0] == 0
                                    && cut[stages] == blocks
                                    && cut.windows(2).all(|pair| pair[0] < pair[1])
                                    && cut_fits(&cut),
                                "{cut:?} for {block_bytes:?} in {room:?}"
                            );
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 50_000);
    }
}
