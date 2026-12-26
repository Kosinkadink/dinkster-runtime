//! C ABI of `dinkster_nn::block_graph`: models declared as JSON by a Python node pack.

use crate::{cstr_to_str, set_err, sync_stream_in, sync_stream_out, DkBackendHandle};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, GpuEvent};
use dinkster_nn::block_graph::{validate_json, BlockGraphEngine};
use std::ffi::{c_char, c_void};
use std::sync::Arc;

pub struct DkBlockGraphHandle {
    backend: Arc<CudaBackend>,
    engine: BlockGraphEngine,
    ext_in_ev: GpuEvent,
    ext_out_ev: GpuEvent,
}

/// Checks `graph_json` against the checkpoint's metadata without a device. Returns 0, or -1
/// with the reason in `dk_last_error_message`; a refused graph's message is
/// `BlockGraphValidationError {json}`.
#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_validate(graph_json: *const c_char, ckpt_path: *const c_char) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_block_graph_validate");
    let res = (|| -> Result<()> {
        validate_json(cstr_to_str(graph_json)?, cstr_to_str(ckpt_path)?).map(|_| ())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Validates the graph, then loads its weights. Null on failure; nothing is allocated on the
/// device for a graph that fails validation.
#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_create(
    bh: *const DkBackendHandle,
    graph_json: *const c_char,
    ckpt_path: *const c_char,
) -> *mut DkBlockGraphHandle {
    let _span = dinkster_hal::span_trace::call("dk_block_graph_create");
    let res = (|| -> Result<DkBlockGraphHandle> {
        let backend = Arc::clone(crate::ungranted_backend(bh)?);
        let engine = BlockGraphEngine::load(&backend, cstr_to_str(graph_json)?, cstr_to_str(ckpt_path)?)?;
        Ok(DkBlockGraphHandle {
            ext_in_ev: GpuEvent::new_on(&backend)?,
            ext_out_ev: GpuEvent::new_on(&backend)?,
            backend,
            engine,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_destroy(h: *mut DkBlockGraphHandle) {
    let _span = dinkster_hal::span_trace::call("dk_block_graph_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_num_resident(h: *const DkBlockGraphHandle) -> usize {
    h.as_ref().map_or(0, |h| h.engine.num_resident_blocks())
}

#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_park(h: *mut DkBlockGraphHandle) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_block_graph_park");
    let res = (|| -> Result<()> {
        let Some(handle) = h.as_mut() else {
            bail!("Null DkBlockGraphHandle");
        };
        handle.engine.park_to_pinned_host()
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Runs one forward pass on the caller's stream order. `seq_names[i]` is bound to
/// `seq_lens[i]`; `io_names[i]` is the input or output whose device memory is `io_ptrs[i]`.
#[no_mangle]
pub unsafe extern "C" fn dk_block_graph_run(
    h: *mut DkBlockGraphHandle,
    batch: usize,
    seq_names: *const *const c_char,
    seq_lens: *const usize,
    n_seqs: usize,
    io_names: *const *const c_char,
    io_ptrs: *const *mut c_void,
    n_io: usize,
    caller_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_block_graph_run");
    let res = (|| -> Result<()> {
        crate::ensure_no_managed_call(crate::Ungranted::Call)?;
        let Some(handle) = h.as_mut() else {
            bail!("Null DkBlockGraphHandle");
        };
        let mut seqs = Vec::with_capacity(n_seqs);
        for i in 0..n_seqs {
            seqs.push((cstr_to_str(*seq_names.add(i))?, *seq_lens.add(i)));
        }
        let mut io = Vec::with_capacity(n_io);
        for i in 0..n_io {
            io.push((cstr_to_str(*io_names.add(i))?, *io_ptrs.add(i)));
        }
        sync_stream_in(&handle.backend, &handle.ext_in_ev, caller_stream)?;
        handle.engine.run(batch, &seqs, &io)?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, caller_stream)
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}
