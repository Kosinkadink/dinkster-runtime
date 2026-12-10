//! Multi-GPU collectives and Ulysses all-to-all scatters (`kernels.cu`, `mgpu_*` and `ulysses_*`).
//!
//! Vulkan has no peer access between devices, so these entry points run only when every
//! buffer they touch lives on the device of the calling stream: a single-rank clique, or
//! peer buffers that all happen to be allocations of this device. Each entry point checks
//! every pointer it reads or writes against the device's live allocations (including
//! imported pinned host ranges) and panics, naming the function, instead of letting the GPU
//! fault. Collectives whose CUDA kernels spin on flags written by other ranks
//! (`dk_mgpu_system_barrier` and the all-reduce for more than one rank, and the token
//! broadcast on ranks other than 0) would wait forever on one stream, so they panic.

use super::shaders::{
    MGPU_ALLREDUCE_1RANK, MGPU_BCAST_TOKEN, MGPU_HEADS_TO_SEQ, MGPU_REDUCE_PEERS, MGPU_SEQ_TO_HEADS,
};
use super::{addr, elems, launch};
use dinkster_hal::vulkan::Stream;
use std::ffi::c_void;

/// Largest clique the CUDA kernels address (`MgpuPeerPtrs8`).
const MAX_RANKS: i32 = 8;
/// Ring slots per rank and `u64` spacing of per-rank flags (`MGPU_RING_SLOTS`, `MGPU_FLAG_STRIDE`).
const RING_SLOTS: i64 = 8;
const FLAG_STRIDE: i64 = 16;

/// Panics unless `bytes` bytes at `p` lie inside one allocation of the stream's device.
fn require(s: &Stream, func: &str, what: &str, p: u64, bytes: i64) {
    if bytes > 0 && (p == 0 || !s.owns_range(p, bytes as usize)) {
        panic!(
            "{func}: {what} ({p:#x}, {bytes} bytes) is not inside an allocation of this Vulkan \
             device; Vulkan runs multi-GPU collectives only on buffers of the calling device"
        );
    }
}

/// Element range `[lo, hi]` covered by `sum(stride * index)` with each index in `0..count`.
fn span(terms: &[(i64, i64)]) -> (i64, i64) {
    terms.iter().fold((0, 0), |(lo, hi), &(stride, count)| {
        let last = stride * (count - 1);
        (lo + last.min(0), hi + last.max(0))
    })
}

/// Checks a BF16 tensor at `base` whose elements are `offset + sum(stride * index)`: one
/// allocation must hold `base` itself and every element, so an overrun into a neighbouring
/// allocation is caught too.
fn require_span(s: &Stream, func: &str, what: &str, base: u64, offset: i64, terms: &[(i64, i64)]) {
    let (lo, hi) = span(terms);
    let first = (offset + lo).min(0);
    let end = (offset + hi + 1).max(0);
    require(
        s,
        func,
        what,
        base.wrapping_add((first * 2) as u64),
        (end - first) * 2,
    );
}

/// The first `world_size` host pointers, with unused slots repeating the first one so no
/// shader slot holds an invalid address.
unsafe fn peers(host: *const *mut c_void, world_size: i32) -> [u64; 8] {
    let first = *host as u64;
    std::array::from_fn(|i| {
        if (i as i32) < world_size {
            *host.add(i) as u64
        } else {
            first
        }
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AllreduceArgs {
    src: u64,
    residual: u64,
    out: u64,
    ring: u64,
    local_seq: u64,
    ready: u64,
    ack: u64,
    slot_stride: i32,
    count: i32,
    flags: i32,
    pad: i32,
}

/// Sums `local_src` over the ranks' ring slots (plus `residual_bf16`) into `out_bf16` and
/// advances the rank's sequence and flags like the CUDA kernel. Only a single rank
/// (`world_size == 1`, `rank == 0`) runs on Vulkan; its acknowledgement and readiness waits
/// are already satisfied by its own previous call, so the kernel skips them.
pub unsafe fn dk_mgpu_allreduce_1cta_bf16(
    local_src: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    ring_bases_host: *const *mut c_void,
    local_seq_dev: *mut u64,
    ready_flags_dev: *mut u64,
    ack_flags_dev: *mut u64,
    rank: i32,
    world_size: i32,
    slot_stride_elems: i32,
    count: i32,
    stream: *mut c_void,
) {
    const F: &str = "dk_mgpu_allreduce_1cta_bf16";
    if count <= 0 || world_size <= 0 || world_size > MAX_RANKS {
        return;
    }
    assert!(
        world_size == 1,
        "{F}: world_size {world_size} needs other ranks to publish their ring slots, which \
         would wait forever without peer access between Vulkan devices"
    );
    assert!(
        rank == 0,
        "{F}: rank {rank} is outside the single-rank clique"
    );
    let s = super::stream(stream);
    let n = count as i64;
    let ring = *ring_bases_host as u64;
    require(s, F, "local_src", addr(local_src), n * 2);
    if !residual_bf16.is_null() {
        require(s, F, "residual_bf16", addr(residual_bf16), n * 2);
    }
    require(s, F, "out_bf16", addr(out_bf16), n * 2);
    require_span(
        s,
        F,
        "ring slot",
        ring,
        0,
        &[(slot_stride_elems as i64, RING_SLOTS), (1, n)],
    );
    require(s, F, "local_seq_dev", addr(local_seq_dev), 8);
    let flag_bytes = (rank as i64 * FLAG_STRIDE + 1) * 8;
    require(s, F, "ready_flags_dev", addr(ready_flags_dev), flag_bytes);
    require(s, F, "ack_flags_dev", addr(ack_flags_dev), flag_bytes);
    let args = AllreduceArgs {
        src: addr(local_src),
        residual: s.or_null_page(addr(residual_bf16)),
        out: addr(out_bf16),
        ring,
        local_seq: addr(local_seq_dev),
        ready: addr(ready_flags_dev),
        ack: addr(ack_flags_dev),
        slot_stride: slot_stride_elems,
        count,
        flags: !residual_bf16.is_null() as i32,
        pad: 0,
    };
    launch(s, &MGPU_ALLREDUCE_1RANK, &args, [1, 1, 1]);
}

/// A no-op for a single rank, as in CUDA. More ranks would wait on flags of other devices.
pub unsafe fn dk_mgpu_system_barrier(
    local_seq_dev: *mut u64,
    ready_flags_dev: *mut u64,
    rank: i32,
    world_size: i32,
    stream: *mut c_void,
) {
    let _ = (local_seq_dev, ready_flags_dev, rank, stream);
    if world_size <= 1 {
        return;
    }
    panic!(
        "dk_mgpu_system_barrier: a barrier across {world_size} ranks needs peer access between \
         devices, which Vulkan does not provide"
    );
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ReduceArgs {
    peer: [u64; 8],
    residual: u64,
    out: u64,
    count: u64,
    world_size: i32,
    flags: i32,
}

pub unsafe fn dk_mgpu_reduce_peers_bf16(
    peer_srcs_host: *const *mut c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    world_size: i32,
    count: i64,
    stream: *mut c_void,
) {
    const F: &str = "dk_mgpu_reduce_peers_bf16";
    if count <= 0 || world_size <= 0 || world_size > MAX_RANKS {
        return;
    }
    let s = super::stream(stream);
    let peer = peers(peer_srcs_host, world_size);
    for (p, &ptr) in peer.iter().enumerate().take(world_size as usize) {
        require(s, F, &format!("peer_srcs[{p}]"), ptr, count * 2);
    }
    if !residual_bf16.is_null() {
        require(s, F, "residual_bf16", addr(residual_bf16), count * 2);
    }
    require(s, F, "out_bf16", addr(out_bf16), count * 2);
    let args = ReduceArgs {
        peer,
        residual: s.or_null_page(addr(residual_bf16)),
        out: addr(out_bf16),
        count: count as u64,
        world_size,
        flags: !residual_bf16.is_null() as i32,
    };
    launch(s, &MGPU_REDUCE_PEERS, &args, elems(count as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BcastArgs {
    cur_tok: u64,
    tok_ring: u64,
    local_seq: u64,
    ready: u64,
}

/// Rank 0 publishes `*cur_tok_dev` into the token ring. Other ranks would wait for rank 0's
/// flag on another device, so they panic.
pub unsafe fn dk_mgpu_bcast_sampled_token(
    cur_tok_dev: *mut i32,
    gen_ids_dev: *mut i32,
    step_idx_dev: *mut i32,
    cache_pos_dev: *mut i32,
    tok_ring_dev: *mut i32,
    local_tok_seq_dev: *mut u64,
    tok_ready_flag_dev: *mut u64,
    rank: i32,
    max_steps: i32,
    stream: *mut c_void,
) {
    const F: &str = "dk_mgpu_bcast_sampled_token";
    let _ = (gen_ids_dev, step_idx_dev, cache_pos_dev, max_steps);
    assert!(
        rank == 0,
        "{F}: rank {rank} would wait for rank 0's token on another device, which needs peer \
         access that Vulkan does not provide"
    );
    let s = super::stream(stream);
    require(s, F, "cur_tok_dev", addr(cur_tok_dev), 4);
    require(s, F, "tok_ring_dev", addr(tok_ring_dev), RING_SLOTS * 4);
    require(s, F, "local_tok_seq_dev", addr(local_tok_seq_dev), 8);
    require(s, F, "tok_ready_flag_dev", addr(tok_ready_flag_dev), 8);
    let args = BcastArgs {
        cur_tok: addr(cur_tok_dev),
        tok_ring: addr(tok_ring_dev),
        local_seq: addr(local_tok_seq_dev),
        ready: addr(tok_ready_flag_dev),
    };
    launch(s, &MGPU_BCAST_TOKEN, &args, [1, 1, 1]);
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UlyssesArgs {
    peer: [u64; 8],
    src: u64,
    b_stride: i64,
    s_stride: i64,
    rank: i32,
    world_size: i32,
    b_count: i32,
    s_local: i32,
    h_local: i32,
    head_dim: i32,
}

pub unsafe fn dk_ulysses_scatter_seq_to_heads_p2p_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    src_s_stride: i64,
    peer_recv_bufs_host: *const *mut c_void,
    rank: i32,
    world_size: i32,
    b_count: i32,
    s_local: i32,
    h_local: i32,
    head_dim: i32,
    stream: *mut c_void,
) {
    const F: &str = "dk_ulysses_scatter_seq_to_heads_p2p_bf16";
    let total = b_count as i64 * s_local as i64 * (world_size * h_local) as i64 * head_dim as i64;
    if total <= 0 || world_size <= 0 || world_size > MAX_RANKS {
        return;
    }
    let s = super::stream(stream);
    let (b, sl, hl, d) = (
        b_count as i64,
        s_local as i64,
        h_local as i64,
        head_dim as i64,
    );
    let h_total = world_size as i64 * hl;
    require_span(
        s,
        F,
        "src_bf16",
        addr(src_bf16),
        0,
        &[(src_b_stride, b), (src_s_stride, sl), (1, h_total * d)],
    );
    let peer = peers(peer_recv_bufs_host, world_size);
    let s_total = world_size as i64 * sl;
    for (p, &ptr) in peer.iter().enumerate().take(world_size as usize) {
        // Rows `rank * s_local ..` of the peer's `[b, s_total, h_local, d]` buffer.
        require_span(
            s,
            F,
            &format!("peer_recv_bufs[{p}]"),
            ptr,
            rank as i64 * sl * hl * d,
            &[(s_total * hl * d, b), (hl * d, sl), (1, hl * d)],
        );
    }
    let args = UlyssesArgs {
        peer,
        src: addr(src_bf16),
        b_stride: src_b_stride,
        s_stride: src_s_stride,
        rank,
        world_size,
        b_count,
        s_local,
        h_local,
        head_dim,
    };
    launch(s, &MGPU_SEQ_TO_HEADS, &args, elems(total as u64));
}

pub unsafe fn dk_ulysses_scatter_heads_to_seq_p2p_bf16(
    local_attn_bf16: *const c_void,
    peer_out_bufs_host: *const *mut c_void,
    dst_b_stride: i64,
    dst_s_stride: i64,
    rank: i32,
    world_size: i32,
    b_count: i32,
    s_local: i32,
    h_local: i32,
    head_dim: i32,
    stream: *mut c_void,
) {
    const F: &str = "dk_ulysses_scatter_heads_to_seq_p2p_bf16";
    let total = b_count as i64 * (world_size * s_local) as i64 * h_local as i64 * head_dim as i64;
    if total <= 0 || world_size <= 0 || world_size > MAX_RANKS {
        return;
    }
    let s = super::stream(stream);
    let (b, sl, hl, d) = (
        b_count as i64,
        s_local as i64,
        h_local as i64,
        head_dim as i64,
    );
    require(s, F, "local_attn_bf16", addr(local_attn_bf16), total * 2);
    let peer = peers(peer_out_bufs_host, world_size);
    for (p, &ptr) in peer.iter().enumerate().take(world_size as usize) {
        // Heads `rank * h_local ..` of the peer's `[b, s_local, h_total, d]` output.
        require_span(
            s,
            F,
            &format!("peer_out_bufs[{p}]"),
            ptr,
            rank as i64 * hl * d,
            &[(dst_b_stride, b), (dst_s_stride, sl), (1, hl * d)],
        );
    }
    let args = UlyssesArgs {
        peer,
        src: addr(local_attn_bf16),
        b_stride: dst_b_stride,
        s_stride: dst_s_stride,
        rank,
        world_size,
        b_count,
        s_local,
        h_local,
        head_dim,
    };
    launch(s, &MGPU_HEADS_TO_SEQ, &args, elems(total as u64));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;
    use crate::vulkan::DT_BF16;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::ptr::null;

    fn bf(v: f32) -> f32 {
        round(&[v], DT_BF16)[0]
    }

    fn u64s(dev: &Dev, p: u64, n: usize) -> Vec<u64> {
        bytemuck::cast_slice(&dev.download_bytes(p, n * 8)).to_vec()
    }

    fn upload_u64(dev: &Dev, vals: &[u64]) -> u64 {
        dev.upload_bytes(bytemuck::cast_slice(vals))
    }

    fn panic_text(r: std::thread::Result<()>) -> String {
        let e = r.expect_err("the call should panic");
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }

    /// Two single-rank all-reduce calls wrap the ring from slot 7 to slot 0, leave the other
    /// slots alone, add the residual only when given, and set the sequence, ready and
    /// acknowledgement counters of rank 0 only.
    #[test]
    fn single_rank_allreduce_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (count, stride) = (300usize, 320usize);
        let ring0 = round(&values(8 * stride, 61, 5.0), DT_BF16);
        let ring = dev.upload(&ring0, DT_BF16);
        let rings = [ring as *mut c_void];
        let seq = upload_u64(&dev, &[6]);
        let sentinel = vec![0xAAAA_u64; 2 * FLAG_STRIDE as usize];
        let (ready, ack) = (upload_u64(&dev, &sentinel), upload_u64(&dev, &sentinel));
        let src1 = round(&values(count, 62, 2.0), DT_BF16);
        let src2 = round(&values(count, 63, 2.0), DT_BF16);
        let res = round(&values(count, 64, 3.0), DT_BF16);
        let (p1, p2, pres) = (
            dev.upload(&src1, DT_BF16),
            dev.upload(&src2, DT_BF16),
            dev.upload(&res, DT_BF16),
        );
        let (out1, out2) = (dev.alloc(count * 2), dev.alloc(count * 2));
        let call = |src: u64, residual: *const c_void, out: u64| unsafe {
            dk_mgpu_allreduce_1cta_bf16(
                src as _,
                residual,
                out as _,
                rings.as_ptr(),
                seq as _,
                ready as _,
                ack as _,
                0,
                1,
                stride as i32,
                count as i32,
                st,
            )
        };
        call(p1, pres as _, out1);
        let want: Vec<f32> = res.iter().zip(&src1).map(|(r, x)| bf(r + x)).collect();
        assert_eq!(dev.download(out1, count, DT_BF16), want);
        assert_eq!(u64s(&dev, seq, 1), [7]);
        let mut want_ring = ring0.clone();
        want_ring[7 * stride..][..count].copy_from_slice(&src1);
        assert_eq!(dev.download(ring, 8 * stride, DT_BF16), want_ring);

        call(p2, null(), out2);
        assert_eq!(dev.download(out2, count, DT_BF16), src2);
        want_ring[..count].copy_from_slice(&src2);
        assert_eq!(dev.download(ring, 8 * stride, DT_BF16), want_ring);
        assert_eq!(u64s(&dev, seq, 1), [8]);
        let mut want_flags = sentinel.clone();
        want_flags[0] = 8;
        assert_eq!(u64s(&dev, ready, sentinel.len()), want_flags);
        assert_eq!(u64s(&dev, ack, sentinel.len()), want_flags);
    }

    /// Element-wise FP32 sum of three peer buffers on this device, with and without residual.
    #[test]
    fn reduce_peers_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let count = 1000usize;
        let srcs: Vec<Vec<f32>> = (0..3)
            .map(|k| round(&values(count, 70 + k, 2.0), DT_BF16))
            .collect();
        let ptrs: Vec<*mut c_void> = srcs
            .iter()
            .map(|v| dev.upload(v, DT_BF16) as *mut c_void)
            .collect();
        let res = round(&values(count, 74, 4.0), DT_BF16);
        let pres = dev.upload(&res, DT_BF16);
        let out = dev.alloc(count * 2);
        for with_res in [true, false] {
            let residual = if with_res {
                pres as *const c_void
            } else {
                null()
            };
            unsafe {
                dk_mgpu_reduce_peers_bf16(ptrs.as_ptr(), residual, out as _, 3, count as i64, st)
            };
            let want: Vec<f32> = (0..count)
                .map(|i| {
                    let start = if with_res { res[i] } else { 0.0 };
                    bf(srcs.iter().fold(start, |a, v| a + v[i]))
                })
                .collect();
            assert_eq!(dev.download(out, count, DT_BF16), want);
        }
    }

    /// Both Ulysses scatters for rank 1 of 2 against the CUDA index math: strided fused-QKV
    /// source rows into the peers' `[b, s_total, h_local, d]` buffers, and attention output
    /// back into padded `[b, s_local, h_total, d]` rows; elements owned by rank 0 stay as
    /// they were.
    #[test]
    fn ulysses_scatters_match_index_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (ws, rank, b, sl, hl, d) = (2usize, 1usize, 2usize, 3usize, 2usize, 5usize);
        let (h_total, s_total) = (ws * hl, ws * sl);

        let s_stride = 3 * h_total * d;
        let b_stride = sl * s_stride + 7;
        let src = round(&values(b * b_stride, 81, 3.0), DT_BF16);
        let psrc = dev.upload(&src, DT_BF16);
        let recv_n = b * s_total * hl * d;
        let recv0: Vec<Vec<f32>> = (0..ws)
            .map(|p| round(&values(recv_n, 82 + p as u64, 9.0), DT_BF16))
            .collect();
        let recv: Vec<*mut c_void> = recv0
            .iter()
            .map(|v| dev.upload(v, DT_BF16) as *mut c_void)
            .collect();
        unsafe {
            dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                psrc as _,
                b_stride as i64,
                s_stride as i64,
                recv.as_ptr(),
                rank as i32,
                ws as i32,
                b as i32,
                sl as i32,
                hl as i32,
                d as i32,
                st,
            )
        };
        let mut want = recv0.clone();
        for bi in 0..b {
            for s in 0..sl {
                for h in 0..h_total {
                    for e in 0..d {
                        let row = bi * s_total + rank * sl + s;
                        want[h / hl][(row * hl + h % hl) * d + e] =
                            src[bi * b_stride + s * s_stride + h * d + e];
                    }
                }
            }
        }
        for p in 0..ws {
            assert_eq!(dev.download(recv[p] as u64, recv_n, DT_BF16), want[p]);
        }

        let attn = round(&values(b * s_total * hl * d, 85, 3.0), DT_BF16);
        let pattn = dev.upload(&attn, DT_BF16);
        let dst_s = h_total * d + 3;
        let dst_b = sl * dst_s + 5;
        let out0: Vec<Vec<f32>> = (0..ws)
            .map(|p| round(&values(b * dst_b, 86 + p as u64, 9.0), DT_BF16))
            .collect();
        let outs: Vec<*mut c_void> = out0
            .iter()
            .map(|v| dev.upload(v, DT_BF16) as *mut c_void)
            .collect();
        unsafe {
            dk_ulysses_scatter_heads_to_seq_p2p_bf16(
                pattn as _,
                outs.as_ptr(),
                dst_b as i64,
                dst_s as i64,
                rank as i32,
                ws as i32,
                b as i32,
                sl as i32,
                hl as i32,
                d as i32,
                st,
            )
        };
        let mut want = out0.clone();
        for bi in 0..b {
            for sg in 0..s_total {
                for h in 0..hl {
                    for e in 0..d {
                        let at = bi * dst_b + (sg % sl) * dst_s + (rank * hl + h) * d + e;
                        want[sg / sl][at] = attn[((bi * s_total + sg) * hl + h) * d + e];
                    }
                }
            }
        }
        for p in 0..ws {
            assert_eq!(dev.download(outs[p] as u64, b * dst_b, DT_BF16), want[p]);
        }
    }

    /// Rank 0 publishes the current token into consecutive ring slots, wrapping at 8, sets
    /// the ready flag to the new sequence and leaves the step counters alone.
    #[test]
    fn rank0_token_broadcast_publishes_ring_slot() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let ring = dev.upload_i32(&[-1; 8]);
        let seq = upload_u64(&dev, &[6]);
        let ready = upload_u64(&dev, &[0]);
        let gen = dev.upload_i32(&[-5; 4]);
        let step = dev.upload_i32(&[2]);
        let cpos = dev.upload_i32(&[40]);
        for tok in [1234, 99] {
            let cur = dev.upload_i32(&[tok]);
            unsafe {
                dk_mgpu_bcast_sampled_token(
                    cur as _, gen as _, step as _, cpos as _, ring as _, seq as _, ready as _, 0,
                    4, st,
                )
            };
        }
        let ring_got: Vec<i32> = bytemuck::cast_slice(&dev.download_bytes(ring, 32)).to_vec();
        assert_eq!(ring_got, [99, -1, -1, -1, -1, -1, -1, 1234]);
        assert_eq!(u64s(&dev, seq, 1), [8]);
        assert_eq!(u64s(&dev, ready, 1), [8]);
        let ints = |p: u64, n: usize| -> Vec<i32> {
            bytemuck::cast_slice(&dev.download_bytes(p, n * 4)).to_vec()
        };
        assert_eq!(
            (ints(gen, 4), ints(step, 1), ints(cpos, 1)),
            (vec![-5; 4], vec![2], vec![40])
        );
    }

    /// Calls that would wait on other devices, and pointers outside this device's
    /// allocations, panic with the function's name instead of hanging or faulting; the
    /// single-rank barrier is a no-op.
    #[test]
    fn collectives_reject_what_one_device_cannot_run() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let a = dev.alloc(64);
        let flags = upload_u64(&dev, &[0; 32]);
        unsafe { dk_mgpu_system_barrier(flags as _, flags as _, 0, 1, st) };
        assert_eq!(u64s(&dev, flags, 32), [0; 32]);
        let msg = panic_text(catch_unwind(AssertUnwindSafe(|| unsafe {
            dk_mgpu_system_barrier(flags as _, flags as _, 0, 2, st)
        })));
        assert!(msg.contains("dk_mgpu_system_barrier"), "{msg}");

        let rings = [a as *mut c_void, a as *mut c_void];
        let msg = panic_text(catch_unwind(AssertUnwindSafe(|| unsafe {
            dk_mgpu_allreduce_1cta_bf16(
                a as _,
                null(),
                a as _,
                rings.as_ptr(),
                flags as _,
                flags as _,
                flags as _,
                0,
                2,
                4,
                4,
                st,
            )
        })));
        assert!(msg.contains("dk_mgpu_allreduce_1cta_bf16"), "{msg}");

        // A peer address past the end of every allocation of this device.
        let foreign = [a as *mut c_void, (a + (1 << 40)) as *mut c_void];
        let msg = panic_text(catch_unwind(AssertUnwindSafe(|| unsafe {
            dk_mgpu_reduce_peers_bf16(foreign.as_ptr(), null(), a as _, 2, 8, st)
        })));
        assert!(
            msg.contains("dk_mgpu_reduce_peers_bf16") && msg.contains("peer_srcs[1]"),
            "{msg}"
        );

        // Rank 1's rows of the second peer buffer run past the end of its allocation.
        let (block, mapped) = dev.ctx.alloc(64).expect("device allocation");
        let tail = block + mapped as u64 - 16;
        let msg = panic_text(catch_unwind(AssertUnwindSafe(|| unsafe {
            let recv = [a as *mut c_void, tail as *mut c_void];
            dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                a as _,
                8,
                4,
                recv.as_ptr(),
                1,
                2,
                1,
                2,
                1,
                4,
                st,
            )
        })));
        assert!(msg.contains("peer_recv_bufs[1]"), "{msg}");
        dev.ctx.free(block, mapped);

        let msg = panic_text(catch_unwind(AssertUnwindSafe(|| unsafe {
            dk_mgpu_bcast_sampled_token(
                a as _, a as _, a as _, a as _, a as _, flags as _, flags as _, 1, 4, st,
            )
        })));
        assert!(msg.contains("dk_mgpu_bcast_sampled_token"), "{msg}");
    }
}
