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

/// Device memory that holds hidden state where one stage ends and the next begins.
#[derive(Debug, Clone, Copy)]
pub struct CarriedBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

/// Called by a forward with the buffers of its hidden state, on the stage's backend.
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
pub fn run_block_pipeline<Out>(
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
            let mut hand_on = |_: &Arc<CudaBackend>, src: &[CarriedBuf]| -> Result<()> {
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
/// workspace and the weights every stage holds.
///
/// `previous` is kept when it still fits, because moving a cut reads the moved blocks
/// again on both devices. Otherwise the blocks are shared in proportion to the room, so
/// that each device keeps slack. `None` when the rooms together cannot hold the model with
/// at least one block on every stage.
pub fn split_blocks_by_room(
    block_bytes: &[usize],
    room: &[usize],
    previous: Option<&[usize]>,
) -> Option<Vec<usize>> {
    let (blocks, stages) = (block_bytes.len(), room.len());
    if stages == 0 || blocks < stages {
        return None;
    }
    let fits = |bounds: &[usize]| {
        bounds.len() == stages + 1
            && bounds[0] == 0
            && bounds[stages] == blocks
            && (0..stages).all(|s| {
                bounds[s] < bounds[s + 1]
                    && block_bytes[bounds[s]..bounds[s + 1]].iter().sum::<usize>() <= room[s]
            })
    };
    if let Some(previous) = previous.filter(|p| fits(p)) {
        return Some(previous.to_vec());
    }
    let total: usize = block_bytes.iter().sum();
    let total_room: usize = room.iter().sum();
    if total > total_room {
        return None;
    }
    // In proportion to the room: stage `s` ends at the first block that brings the bytes
    // so far to its share.
    let mut bounds = vec![0usize; stages + 1];
    let (mut at, mut bytes_so_far, mut room_so_far) = (0usize, 0usize, 0usize);
    for s in 0..stages - 1 {
        room_so_far += room[s];
        let share = (total as u128 * room_so_far as u128 / total_room.max(1) as u128) as usize;
        let last_start = blocks - (stages - 1 - s);
        at = (at + 1).min(last_start);
        bytes_so_far += block_bytes[at - 1];
        while at < last_start && bytes_so_far + block_bytes[at] <= share {
            bytes_so_far += block_bytes[at];
            at += 1;
        }
        bounds[s + 1] = at;
    }
    bounds[stages] = blocks;
    if fits(&bounds) {
        return Some(bounds);
    }
    // Blocks of unequal size can miss a share by one block: fill each stage in turn.
    let mut at = 0usize;
    for s in 0..stages - 1 {
        let last_start = blocks - (stages - 1 - s);
        let mut left = room[s];
        let start = at;
        while at < last_start && block_bytes[at] <= left {
            left -= block_bytes[at];
            at += 1;
        }
        if at == start {
            return None;
        }
        bounds[s + 1] = at;
    }
    fits(&bounds).then_some(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_follow_the_room_and_a_cut_that_still_fits_is_kept() {
        let blocks = [10usize; 10];
        // Equal rooms cut in the middle; unequal rooms move the cut toward the larger.
        assert_eq!(split_blocks_by_room(&blocks, &[60, 60], None), Some(vec![0, 5, 10]));
        assert_eq!(split_blocks_by_room(&blocks, &[80, 40], None), Some(vec![0, 6, 10]));
        assert_eq!(split_blocks_by_room(&blocks, &[30, 90], None), Some(vec![0, 2, 10]));
        // A previous cut stays while both sides fit, and moves when one no longer does.
        assert_eq!(
            split_blocks_by_room(&blocks, &[80, 40], Some(&[0, 7, 10])),
            Some(vec![0, 7, 10])
        );
        assert_eq!(
            split_blocks_by_room(&blocks, &[60, 60], Some(&[0, 7, 10])),
            Some(vec![0, 5, 10])
        );
        // Rooms that together cannot hold the model, or one too small for a block.
        assert_eq!(split_blocks_by_room(&blocks, &[40, 50], None), None);
        assert_eq!(split_blocks_by_room(&blocks, &[5, 200], None), None);
        // One stage is the whole model when it fits.
        assert_eq!(split_blocks_by_room(&blocks, &[100], None), Some(vec![0, 10]));
        assert_eq!(split_blocks_by_room(&blocks, &[99], None), None);
    }

    #[test]
    fn blocks_of_unequal_size_are_cut_where_each_side_fits() {
        // Flux has large double blocks before small single ones.
        let blocks = [30usize, 30, 30, 10, 10, 10, 10, 10, 10];
        let total: usize = blocks.iter().sum();
        assert_eq!(total, 150);
        // The share by bytes would put the cut inside the third block; it cannot fit there.
        let bounds = split_blocks_by_room(&blocks, &[70, 100], None).unwrap();
        assert_eq!(bounds, vec![0, 2, 9]);
        let bounds = split_blocks_by_room(&blocks, &[100, 60], None).unwrap();
        assert_eq!(bounds, vec![0, 3, 9]);
        assert!(blocks[bounds[1]..].iter().sum::<usize>() <= 60);
    }
}
