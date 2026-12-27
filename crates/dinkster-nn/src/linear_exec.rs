//! Linear, GEMV, and Multi-GPU Ulysses Attention Execution Dispatch (`dinkster-nn::linear_exec`).

use super::*;

/// Shared P2P `AllToAll` context for `CUgraph`-capturable Ulysses Sequence Parallelism (`2..=8` GPUs).
/// Partitioned across `MultiGpuCommClique::large_ptrs_dev()` (`[Q | K | V | Out]`).
pub struct UlyssesAttentionContext {
    pub rank: usize,
    pub world_size: usize,
    pub peer_q_ptrs: Vec<*mut c_void>,
    pub peer_k_ptrs: Vec<*mut c_void>,
    pub peer_v_ptrs: Vec<*mut c_void>,
    pub peer_out_ptrs: Vec<*mut c_void>,
    pub local_attn_scratch: *mut c_void,
    pub bar_seq: *mut u64,
    pub bar_ready: *mut u64,
    pub quarter_cap_bytes: usize,
}

unsafe impl Send for UlyssesAttentionContext {}
unsafe impl Sync for UlyssesAttentionContext {}

impl UlyssesAttentionContext {
    pub fn from_clique(
        clique: &MultiGpuCommClique,
        rank: usize,
        local_attn_scratch: *mut c_void,
    ) -> Self {
        let world_size = clique.world_size();
        let quarter = (clique.large_cap_bytes() / 4) & !255;
        let bases = clique.large_ptrs_dev();
        let mut peer_q_ptrs = Vec::with_capacity(world_size);
        let mut peer_k_ptrs = Vec::with_capacity(world_size);
        let mut peer_v_ptrs = Vec::with_capacity(world_size);
        let mut peer_out_ptrs = Vec::with_capacity(world_size);
        for &p in bases {
            unsafe {
                let u = p as *mut u8;
                peer_q_ptrs.push(u as *mut c_void);
                peer_k_ptrs.push(u.add(quarter) as *mut c_void);
                peer_v_ptrs.push(u.add(2 * quarter) as *mut c_void);
                peer_out_ptrs.push(u.add(3 * quarter) as *mut c_void);
            }
        }
        let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);
        Self {
            rank,
            world_size,
            peer_q_ptrs,
            peer_k_ptrs,
            peer_v_ptrs,
            peer_out_ptrs,
            local_attn_scratch,
            bar_seq,
            bar_ready,
            quarter_cap_bytes: quarter,
        }
    }
}

/// Shared model-agnostic BF16 FlashAttention-2 executor with transparent P2P `Ulysses` `AllToAll`
/// sequence parallelism (`[B, S_local, H, D] -> [B, S_total, H/P, D] -> CuTe FA2 -> [B, S_local, H, D]`).
/// When `ulysses` is `None` (or `world_size <= 1`), dispatches directly to `flash_attn_bf16_strided_out_checked` (`0` overhead).
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_attention_bf16_strided_out(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    ulysses: Option<&UlyssesAttentionContext>,
    stream: *mut c_void,
) -> Result<()> {
    let Some(uc) = ulysses.filter(|c| c.world_size > 1) else {
        return flash_attn_bf16_strided_out_checked(
            q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out,
            o_stride_b, o_stride_s, b, sq, skv, hq, hkv, head_dim, is_causal, stream,
        );
    };

    let p = uc.world_size;
    if sq != skv || hq % p != 0 || hkv % p != 0 {
        bail!(
            "Ulysses attention requires sq ({sq}) == skv ({skv}) and hq ({hq}), hkv ({hkv}) divisible by world_size ({p})"
        );
    }
    let hq_local = hq / p;
    let hkv_local = hkv / p;
    let s_global = sq * p;
    let dq_local = hq_local * head_dim;
    let dkv_local = hkv_local * head_dim;
    let need_bytes = b * s_global * dq_local.max(dkv_local) * 2;
    if need_bytes > uc.quarter_cap_bytes {
        bail!(
            "Ulysses P2P buffer too small: need {:.2} MiB, quarter_cap={:.2} MiB",
            need_bytes as f64 / 1048576.0,
            uc.quarter_cap_bytes as f64 / 1048576.0
        );
    }

    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        uc.peer_q_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        sq as i32,
        hq_local as i32,
        head_dim as i32,
        stream,
    );
    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        uc.peer_k_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        skv as i32,
        hkv_local as i32,
        head_dim as i32,
        stream,
    );
    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        uc.peer_v_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        skv as i32,
        hkv_local as i32,
        head_dim as i32,
        stream,
    );
    dk_mgpu_system_barrier(uc.bar_seq, uc.bar_ready, uc.rank as i32, p as i32, stream);

    flash_attn_bf16_checked(
        uc.peer_q_ptrs[uc.rank] as *const c_void,
        s_global * dq_local,
        dq_local,
        uc.peer_k_ptrs[uc.rank] as *const c_void,
        s_global * dkv_local,
        dkv_local,
        uc.peer_v_ptrs[uc.rank] as *const c_void,
        s_global * dkv_local,
        dkv_local,
        uc.local_attn_scratch,
        b,
        s_global,
        s_global,
        hq_local,
        hkv_local,
        head_dim,
        is_causal,
        stream,
    )?;

    let d_full = hq * head_dim;
    dk_ulysses_scatter_heads_to_seq_p2p_bf16(
        uc.local_attn_scratch as *const c_void,
        uc.peer_out_ptrs.as_ptr(),
        (sq * d_full) as i64,
        d_full as i64,
        uc.rank as i32,
        p as i32,
        b as i32,
        sq as i32,
        hq_local as i32,
        head_dim as i32,
        stream,
    );
    dk_mgpu_system_barrier(uc.bar_seq, uc.bar_ready, uc.rank as i32, p as i32, stream);

    let my_out = uc.peer_out_ptrs[uc.rank];
    if out != my_out {
        dk_copy_2d_strided_bf16(
            my_out as *const c_void,
            (sq * d_full) as i64,
            d_full as i64,
            out,
            o_stride_b as i64,
            o_stride_s as i64,
            b as i32,
            sq as i32,
            d_full as i32,
            stream,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_attention_bf16(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    ulysses: Option<&UlyssesAttentionContext>,
    stream: *mut c_void,
) -> Result<()> {
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    exec_attention_bf16_strided_out(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out,
        o_stride_b, o_stride_s, b, sq, skv, hq, hkv, head_dim, is_causal, ulysses, stream,
    )
}

/// Diagnostic: with `DK_MXFP8_DISPATCH` set, prints to stderr the first time an MXFP8
/// layer of a shape multiplies rows natively or decoded, and every thousandth time after.
/// `unsplit` is the row count the layer chose by: the call's own unless it is a share.
fn note_mxfp8_dispatch(path: &'static str, rows: LinearRows, n: usize, k: usize) {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    type Seen = BTreeMap<(&'static str, usize, usize, usize, usize), u64>;
    static ON: OnceLock<bool> = OnceLock::new();
    static SEEN: Mutex<Seen> = Mutex::new(BTreeMap::new());
    if !*ON.get_or_init(|| std::env::var_os("DK_MXFP8_DISPATCH").is_some()) {
        return;
    }
    let mut seen = SEEN.lock().unwrap();
    let count = seen.entry((path, rows.rows, rows.unsplit, n, k)).or_insert(0);
    *count += 1;
    if *count == 1 || *count % 1000 == 0 {
        eprintln!(
            "mxfp8 dispatch: {path} rows={} unsplit={} last={} outputs={n} inputs={k} calls={count}",
            rows.rows,
            rows.unsplit,
            if path == "native" { rows.rows & 31 } else { 0 },
        );
    }
}

/// Scratch workspace required by `exec_linear` when running INT8 or unfused input activations.
pub struct LinearScratch {
    pub q_act_i8: *mut i8,    // [max_M, max_K]
    pub row_scales: *mut f32, // [max_M]
    pub c_i32: *mut i32,      // [max_M, max_N] for integer products or 32 MiB for dequantization
    pub act_buf: *mut c_void, // [max_M, max_K] for dense fallback input_act
}

/// Only the allocator can certify unused bytes starting at `scratch.c_i32` on the compute stream.
pub struct LinearWorkspace<'a> {
    pub scratch: &'a LinearScratch,
    pub available_bytes: usize,
}

/// The rows of a linear call, and the rows of the call one device makes of the same
/// sequence. The two differ only when the call holds one rank's share of a sequence that
/// is divided among ranks. A layer that multiplies some row counts another way than
/// others chooses by the unsplit count, so the ranks compute what one device computes for
/// all of the sequence. A `usize` is a call that is not a share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearRows {
    rows: usize,
    unsplit: usize,
}

impl LinearRows {
    /// `rows` of a call that one device makes with `unsplit` rows.
    pub fn share_of(rows: usize, unsplit: usize) -> Self {
        Self { rows, unsplit }
    }
}

impl From<usize> for LinearRows {
    fn from(rows: usize) -> Self {
        Self { rows, unsplit: rows }
    }
}

/// How an MXFP8 layer multiplies the BF16 rows of a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mxfp8Rows {
    /// With the GPU's native product, where it has one: `aligned` rows where they lie, a
    /// whole number of thirty-twos, and the `last` rows after them, fewer than 32, as a
    /// product of 32 rows in scratch.
    Native { aligned: usize, last: usize },
    /// With the weights decoded to the activation type.
    Decoded,
}

/// The native product takes rows in whole thirty-twos, so a layer of `k` inputs and `n`
/// outputs runs it when the unsplit call has such a count. A share then runs it whatever
/// rows it holds, and decodes where the unsplit call decodes.
fn mxfp8_rows(rows: LinearRows, k: usize, n: usize) -> Mxfp8Rows {
    let unsplit = rows.unsplit;
    if unsplit >= 32 && unsplit % 32 == 0 && k % 32 == 0 && n % 8 == 0 {
        Mxfp8Rows::Native { aligned: rows.rows & !31, last: rows.rows & 31 }
    } else {
        Mxfp8Rows::Decoded
    }
}

/// Bytes at `LinearScratch::c_i32` a layer that decodes its weights may use.
const DEQUANT_SCRATCH_BYTES: usize = 32 << 20;

/// Queues the native MXFP8 product of `aligned + last` BF16 rows at `x` with the weights
/// at `w` into `dst`, as `Mxfp8Rows::Native` divides them, after `act` (0 none, 1 GELU) on
/// the rows. Returns false with nothing queued that writes `dst` when the device has no
/// such product.
///
/// A native row's output does not depend on the rows multiplied beside it, so the last
/// rows equal the ones a product of all the unsplit rows gives them. They are done before
/// the aligned rows write their scales to the same scratch.
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp8_native_product(
    backend: &CudaBackend,
    x: *const c_void,
    act: i32,
    aligned: usize,
    last: usize,
    n: usize,
    k: usize,
    w: *const c_void,
    w_scales_swizzled: *const c_void,
    bias: *const c_void,
    dst: *mut c_void,
    beta: f32,
    scratch: &LinearScratch,
    stream: *mut c_void,
) -> Result<bool> {
    let scale_cols = (((k >> 5) + 3) >> 2) << 2;
    let product = |x: *const c_void, q: *mut u8, scales: *mut u8, c: *mut c_void, rows: usize| {
        let scale_rows = ((rows + 127) >> 7) << 7;
        if scale_rows != rows {
            dinkster_hal::memset_async(scales as *mut c_void, 0, scale_rows * scale_cols, stream)?;
        }
        dinkster_kernels::dk_mxfp8_quantize_act_swizzled(
            x,
            DType::BF16.gemm_code(),
            act,
            q,
            scales,
            rows as i64,
            k as i64,
            stream,
        );
        anyhow::Ok(
            backend
                .gemm_mxfp8_bf16_raw(
                    q as *const c_void,
                    w,
                    scales as *const c_void,
                    w_scales_swizzled,
                    bias,
                    c,
                    rows,
                    n,
                    k,
                    1.0,
                    beta,
                )
                .is_ok(),
        )
    };
    if last == 0 {
        return product(x, scratch.q_act_i8 as *mut u8, scratch.c_i32 as *mut u8, dst, aligned);
    }
    // Both products are known to run before either writes `dst`.
    let planned = |rows: usize| backend.prewarm_gemm(rows, n, k, 6, !bias.is_null()).is_ok();
    if !planned(32) || (aligned != 0 && !planned(aligned)) {
        return Ok(false);
    }
    let align = |bytes: usize| (bytes + 255) & !255;
    let o_q = align(128 * scale_cols);
    let o_x = o_q + align(32 * k);
    let o_c = o_x + align(32 * k * 2);
    if o_c + 32 * n * 2 > DEQUANT_SCRATCH_BYTES {
        bail!("The last {last} rows of a share do not fit the scratch of a layer of {k} inputs and {n} outputs");
    }
    let base = scratch.c_i32 as *mut u8;
    let (x32, c32) = (base.add(o_x), base.add(o_c));
    let (x_last, dst_last) = ((x as *const u8).add(aligned * k * 2), (dst as *mut u8).add(aligned * n * 2));
    dinkster_hal::d2d_copy_async(x32 as *mut c_void, x_last as *const c_void, last * k * 2, stream)?;
    dinkster_hal::memset_async(x32.add(last * k * 2) as *mut c_void, 0, (32 - last) * k * 2, stream)?;
    if beta != 0.0 {
        dinkster_hal::d2d_copy_async(c32 as *mut c_void, dst_last as *const c_void, last * n * 2, stream)?;
        dinkster_hal::memset_async(c32.add(last * n * 2) as *mut c_void, 0, (32 - last) * n * 2, stream)?;
    }
    let mut ran = product(x32 as *const c_void, base.add(o_q), base, c32 as *mut c_void, 32)?;
    if ran {
        dinkster_hal::d2d_copy_async(dst_last as *mut c_void, c32 as *const c_void, last * n * 2, stream)?;
        if aligned != 0 {
            ran = product(x, scratch.q_act_i8 as *mut u8, scratch.c_i32 as *mut u8, dst, aligned)?;
        }
    }
    if !ran {
        bail!("A planned MXFP8 product of {aligned} and {last} rows did not run");
    }
    Ok(true)
}

/// A full projection writes directly to its destination. A partial projection
/// also needs the packed output after the aligned weights, before the next activation.
fn dequant_columns(m: usize, k: usize, n: usize) -> Result<usize> {
    const BYTES: usize = DEQUANT_SCRATCH_BYTES;
    if n <= BYTES / (2 * k) {
        return Ok(n);
    }
    let cols = ((BYTES - 255) / (2 * (k + m))) & !15;
    if cols == 0 {
        bail!("Dequantization scratch cannot fit 16 columns for {m} rows and {k} inputs");
    }
    Ok(cols)
}

/// Pre-warms cached cuBLASLt plans for `spec` at batch/row count `m` outside CUDA Graph capture.
pub fn prewarm_linear(backend: &CudaBackend, spec: &LinearSpec, m: usize) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    let prewarm_tiles = |bias| -> Result<()> {
        let cols = dequant_columns(m, spec.in_features, spec.out_features)?;
        let code = backend.column_tile_gemm_code(DType::BF16);
        for width in [cols, spec.out_features % cols] {
            if width != 0 {
                let _ = backend.prewarm_gemm(m, width, spec.in_features, code, bias);
            }
        }
        Ok(())
    };
    match &spec.encoding {
        LinearEncoding::TelaW4A8 { group_size, svd, .. } => {
            let tile = tela::tile_rows(spec.in_features, *group_size, svd.rank)?;
            for rows in [m.min(tile), m % tile] {
                if rows != 0 {
                    backend.prewarm_gemm(rows, svd.rank, spec.in_features, DType::BF16.gemm_code(), false)?;
                }
            }
            Ok(())
        }
        LinearEncoding::Int8ConvRot { .. } | LinearEncoding::W4A8ConvRot { .. } => {
            backend.prewarm_gemm(m, spec.out_features, spec.in_features, 3, false)
        }
        LinearEncoding::Dense {
            dtype, bias_off, ..
        } => backend.prewarm_gemm(
            m,
            spec.out_features,
            spec.in_features,
            backend.column_tile_gemm_code(*dtype),
            bias_off.is_some(),
        ),
        LinearEncoding::Fp8E4M3 {
            w_scale_is_scalar,
            bias_out_off,
            full_precision_mm,
            svd,
            ..
        } => {
            if *w_scale_is_scalar && !*full_precision_mm {
                let _ = backend.prewarm_gemm(
                    m,
                    spec.out_features,
                    spec.in_features,
                    4,
                    bias_out_off.is_some(),
                );
            }
            prewarm_tiles(bias_out_off.is_some())?;
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(
                    m,
                    sv.rank,
                    spec.in_features,
                    DType::BF16.gemm_code(),
                    false,
                );
                let _ = backend.prewarm_gemm(
                    m,
                    spec.out_features,
                    sv.rank,
                    DType::BF16.gemm_code(),
                    false,
                );
            }
            Ok(())
        }
        LinearEncoding::MxFp8 {
            bias_out_off, svd, ..
        } => {
            if mxfp8_rows(m.into(), spec.in_features, spec.out_features) != Mxfp8Rows::Decoded {
                if backend
                    .prewarm_gemm(
                        m,
                        spec.out_features,
                        spec.in_features,
                        6,
                        bias_out_off.is_some(),
                    )
                    .is_ok()
                {
                    if let Some(sv) = svd {
                        let _ = backend.prewarm_gemm(
                            m,
                            sv.rank,
                            spec.in_features,
                            DType::BF16.gemm_code(),
                            false,
                        );
                        let _ = backend.prewarm_gemm(
                            m,
                            spec.out_features,
                            sv.rank,
                            DType::BF16.gemm_code(),
                            false,
                        );
                    }
                    return Ok(());
                }
            }
            prewarm_tiles(bias_out_off.is_some())?;
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(
                    m,
                    sv.rank,
                    spec.in_features,
                    DType::BF16.gemm_code(),
                    false,
                );
                let _ = backend.prewarm_gemm(
                    m,
                    spec.out_features,
                    sv.rank,
                    DType::BF16.gemm_code(),
                    false,
                );
            }
            Ok(())
        }
        LinearEncoding::Gguf { bias_out_off, .. } => prewarm_tiles(bias_out_off.is_some()),
        LinearEncoding::MixedSiblings { parts } => {
            for part in parts {
                prewarm_linear(backend, &part.spec, m)?;
            }
            Ok(())
        }
        LinearEncoding::NvFp4 {
            svd, bias_out_off, ..
        } => {
            prewarm_tiles(bias_out_off.is_some())?;
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(
                    m,
                    sv.rank,
                    spec.in_features,
                    DType::BF16.gemm_code(),
                    false,
                );
                let _ = backend.prewarm_gemm(
                    m,
                    spec.out_features,
                    sv.rank,
                    DType::BF16.gemm_code(),
                    false,
                );
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_dense_input_act_into(
    x: *const c_void,
    m: usize,
    k: usize,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    dst_buf: *mut c_void,
    stream: *mut c_void,
) -> Result<(*const c_void, usize)> {
    let elem_sz = act_dtype.byte_size();
    match input_act {
        InputAct::None => Ok((x, 0)),
        InputAct::SwiGlu => {
            match act_dtype {
                DType::BF16 => {
                    dinkster_kernels::dk_swiglu_bf16(x, dst_buf, m as i64, k as i64, stream)
                }
                DType::F16 => {
                    dinkster_kernels::dk_swiglu_f16(x, dst_buf, m as i64, k as i64, stream)
                }
                _ => bail!("SwiGLU requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
        InputAct::GeluTanh => {
            match act_dtype {
                DType::BF16 => {
                    dinkster_kernels::dk_gelu_tanh_bf16(x, dst_buf, (m * k) as i64, stream)
                }
                DType::F16 => {
                    dinkster_kernels::dk_gelu_tanh_f16(x, dst_buf, (m * k) as i64, stream)
                }
                _ => bail!("GeluTanh requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
        InputAct::RmsNorm => {
            match act_dtype {
                DType::BF16 => dinkster_kernels::dk_rms_norm_bf16(
                    x, rms_w_ptr, dst_buf, m as i64, k as i64, rms_eps, 0, stream,
                ),
                DType::F16 => dinkster_kernels::dk_rms_norm_f16(
                    x, rms_w_ptr, dst_buf, m as i64, k as i64, rms_eps, 0, stream,
                ),
                _ => bail!("RMSNorm requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn apply_post_gemm_epilogue(
    epi_src: *const c_void,
    m: usize,
    n: usize,
    act_dtype: DType,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    stream: *mut c_void,
) -> Result<()> {
    let elem_sz = act_dtype.byte_size();
    match epilogue {
        EpilogueMode::None => {
            if out as *const c_void != epi_src {
                dinkster_hal::d2d_copy_async(out, epi_src, m * n * elem_sz, stream)?;
            }
            Ok(())
        }
        EpilogueMode::AddResidual => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            match act_dtype {
                DType::BF16 => {
                    dinkster_kernels::dk_add_inplace_bf16(out, epi_src, (m * n) as i64, stream)
                }
                DType::F16 => {
                    dinkster_kernels::dk_add_inplace_f16(out, epi_src, (m * n) as i64, stream)
                }
                DType::F32 => dinkster_kernels::dk_add_inplace_f32(
                    out as *mut f32,
                    epi_src as *const f32,
                    (m * n) as i64,
                    stream,
                ),
                _ => bail!("Unsupported epilogue dtype {act_dtype:?}"),
            }
            Ok(())
        }
        EpilogueMode::SegmentedGate => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_gated_residual_segmented_bf16(
                out,
                epi_src,
                gate_or_scale,
                seg_ids,
                m as i64,
                n as i64,
                stream,
            );
            Ok(())
        }
        EpilogueMode::UniformGateBf16 => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_uniform_gated_residual_bf16(
                out,
                epi_src,
                gate_or_scale as *const c_void,
                m as i64,
                n as i64,
                stream,
            );
            Ok(())
        }
        EpilogueMode::ChannelScale => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_scaled_residual_f16(out, epi_src, gate_or_scale, m as i64, n as i64, stream);
            Ok(())
        }
        EpilogueMode::AddBeforeRound => {
            bail!("adding before rounding needs the GEMM itself to add the residual")
        }
    }
}

/// Where a GEMM serving `epilogue` writes, the beta it runs with, and the epilogue left for
/// `apply_post_gemm_epilogue`. `AddBeforeRound` seeds `out` with the residual and runs the
/// GEMM with beta = 1, so the residual joins the FP32 result before its one rounding. `None`
/// writes `out`; every other mode writes `tmp` and finishes after the GEMM.
unsafe fn gemm_target(
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    out: *mut c_void,
    tmp: *mut c_void,
    out_bytes: usize,
    stream: *mut c_void,
) -> Result<(*mut c_void, f32, EpilogueMode)> {
    match epilogue {
        EpilogueMode::None => Ok((out, 0.0, EpilogueMode::None)),
        EpilogueMode::AddBeforeRound => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, out_bytes, stream)?;
            }
            Ok((out, 1.0, EpilogueMode::None))
        }
        other => Ok((tmp, 0.0, other)),
    }
}

/// `gemm_float_beta` for a dense weight matrix and for a decoded one, whole or a column tile
/// of it: the plan (`column_tile_gemm_code`) rounds a BF16 output once, after the whole dot
/// product and `beta * c`, where the type's default plan may round partial sums along `k` and
/// so lose what the next partial sum would keep. Where the default plan splits the sum depends
/// on `m` and `n`, so with it a row's output would change with the rows computed beside it
/// and with the width of a tile. `f32_ws` is `gemm_float_beta`'s.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_round_once(
    backend: &CudaBackend,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
    dtype: DType,
    beta: f32,
    f32_ws: Option<(*mut c_void, usize)>,
) -> Result<()> {
    if beta != 0.0 && !bias.is_null() {
        return gemm_float_beta(backend, a, b, bias, c, m, n, k, dtype, beta, f32_ws);
    }
    backend.gemm_float_plan_raw(
        a,
        b,
        bias,
        c,
        m,
        n,
        k,
        backend.column_tile_gemm_code(dtype),
        1.0,
        beta,
    )
}

/// Bytes of FP32 product `gemm_float_beta` sums at once.
const BIAS_BEFORE_ROUND_BYTES: usize = 16 << 20;

/// `backend.gemm_float_raw` with alpha 1 that rounds `a @ b^T + bias + beta * c` into `c` once
/// even with a bias and beta not 0, where cuBLASLt rounds the product to the 16-bit output type
/// before its bias epilogue. Then the product, bias and `c` are summed in FP32, a run of rows
/// at a time, in `f32_ws` (pointer and bytes) or else the backend's kernel workspace.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_float_beta(
    backend: &CudaBackend,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
    dtype: DType,
    beta: f32,
    f32_ws: Option<(*mut c_void, usize)>,
) -> Result<()> {
    // An FP32 output loses nothing to that rounding.
    if beta == 0.0 || bias.is_null() || dtype == DType::F32 {
        return backend.gemm_float_raw(a, b, bias, c, m, n, k, dtype, 1.0, beta);
    }
    if dtype != DType::BF16 {
        bail!("adding a residual before rounding through a layer with a bias needs BF16, got {dtype:?}");
    }
    let stream = backend.compute_stream();
    let bias_bytes = (n * 4 + 255) & !255;
    let (ws, cap) = match f32_ws {
        Some(ws) => ws,
        None => backend.kernel_workspace(bias_bytes + f32_product_rows(m, n) * n * 4)?,
    };
    let rows = ((cap - bias_bytes) / (n * 4)).min(m);
    if rows == 0 {
        bail!("{cap} bytes of scratch hold no row of a {n}-wide FP32 product");
    }
    let bias_f32 = ws as *mut f32;
    let acc = (ws as *mut u8).add(bias_bytes) as *mut f32;
    dinkster_kernels::dk_cast_bf16_to_f32(bias, bias_f32, n as i64, stream);
    let mut r0 = 0usize;
    while r0 < m {
        let rn = (m - r0).min(rows);
        let c_rows = (c as *mut u8).add(r0 * n * 2) as *mut c_void;
        dinkster_kernels::dk_cast_bf16_to_f32(c_rows, acc, (rn * n) as i64, stream);
        backend.gemm_bf16_f32_raw(
            (a as *const u8).add(r0 * k * 2) as *const c_void,
            b,
            bias_f32,
            acc,
            rn,
            n,
            k,
            1.0,
            beta,
        )?;
        dinkster_kernels::dk_cast_f32_to_bf16(acc, c_rows, (rn * n) as i64, stream);
        r0 += rn;
    }
    Ok(())
}

/// Rows of an `n`-wide FP32 product `gemm_float_beta` sums at once.
fn f32_product_rows(m: usize, n: usize) -> usize {
    (BIAS_BEFORE_ROUND_BYTES / (n * 4)).clamp(1, m.max(1))
}

#[inline]
fn bias_bytes_if_f32_beta(spec: &LinearSpec, act_dtype: DType) -> usize {
    if act_dtype != DType::BF16 || spec.out_features == 0 {
        return 0;
    }
    let n = spec.out_features;
    let has_bias = match &spec.encoding {
        LinearEncoding::Dense { bias_off, .. } => bias_off.is_some(),
        LinearEncoding::Fp8E4M3 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::MxFp8 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::NvFp4 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::W4A8ConvRot {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::Gguf {
            bias_f32_off,
            bias_out_off,
            ..
        } => bias_f32_off.is_some() || bias_out_off.is_some(),
        LinearEncoding::MixedSiblings { parts } => {
            return parts
                .iter()
                .map(|p| bias_bytes_if_f32_beta(&p.spec, act_dtype))
                .max()
                .unwrap_or(0);
        }
        _ => false,
    };
    if has_bias {
        let bias_bytes = (n * 4 + 255) & !255;
        bias_bytes + BIAS_BEFORE_ROUND_BYTES.max(n * 4)
    } else {
        0
    }
}

/// Copies columns `[c0, c0 + cols)` of the 16-bit `[m, n]` matrix `whole` into the packed
/// `[m, cols]` `tile`: the inverse of the copy that places a finished tile.
unsafe fn load_column_tile(
    whole: *const c_void,
    m: usize,
    n: usize,
    c0: usize,
    cols: usize,
    tile: *mut c_void,
    stream: *mut c_void,
) {
    dk_copy_2d_strided_bf16(
        (whole as *const u8).add(c0 * 2) as *const c_void,
        (m * n) as i64,
        n as i64,
        tile,
        (m * cols) as i64,
        cols as i64,
        1,
        m as i32,
        cols as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_svd_residual_gemm(
    backend: &CudaBackend,
    svd: &SvdResidualSpec,
    base_u8: *const u8,
    x_act: *const c_void,
    m: usize,
    n: usize,
    k: usize,
    act_dtype: DType,
    mid_scratch: *mut c_void,
    y_inout: *mut c_void,
) -> Result<()> {
    if act_dtype != DType::BF16 {
        bail!("SVDQuant residual GEMM requires BF16 activations, got {act_dtype:?}");
    }
    let down_ptr = base_u8.add(svd.down_bf16_off) as *const c_void;
    let up_ptr = base_u8.add(svd.up_bf16_off) as *const c_void;
    backend.gemm_float_raw(
        x_act,
        down_ptr,
        std::ptr::null(),
        mid_scratch,
        m,
        svd.rank,
        k,
        DType::BF16,
        1.0,
        0.0,
    )?;
    backend.gemm_float_raw(
        mid_scratch as *const c_void,
        up_ptr,
        std::ptr::null(),
        y_inout,
        m,
        n,
        svd.rank,
        DType::BF16,
        1.0,
        1.0,
    )
}

/// Pre-warms both cuBLASLt plans AND dynamic shared-memory kernel attributes (`convrot64`, CUTLASS `int8_dequant`)
/// outside CUDA Graph capture so step 0 captures 100% of blocks without `cudaFuncSetAttribute` mid-capture.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prewarm_linear_exec(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    dummy_x: *const c_void,
    m: usize,
    act_dtype: DType,
    input_act: InputAct,
    dummy_rms_w: *const c_void,
    dummy_out: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    prewarm_linear(backend, spec, m)?;
    exec_linear(
        backend,
        spec,
        blob_gpu_base,
        dummy_x,
        m,
        act_dtype,
        input_act,
        dummy_rms_w,
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        dummy_out,
        scratch,
    )
}

/// Maps the kernel workspace `exec_linear` will hand the kernels of `spec` at `m` rows, so
/// that a caller who then holds weights in place (`BlockStreamer::hold_addresses`) does not
/// leave a kernel without scratch memory. Queues no device work.
pub fn reserve_linear_kernel_scratch(
    backend: &CudaBackend,
    spec: &LinearSpec,
    m: usize,
    act_dtype: DType,
) -> Result<()> {
    reserve_linear_kernel_scratch_for_epilogue(
        backend,
        spec,
        m,
        act_dtype,
        EpilogueMode::AddBeforeRound,
    )
}

/// Variant of `reserve_linear_kernel_scratch` when the caller's epilogue is known: FP32
/// bias-before-round accumulation scratch (`gemm_float_beta`) is reserved only when `epilogue`
/// is `EpilogueMode::AddBeforeRound`.
pub fn reserve_linear_kernel_scratch_for_epilogue(
    backend: &CudaBackend,
    spec: &LinearSpec,
    m: usize,
    act_dtype: DType,
    epilogue: EpilogueMode,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    let needs_f32_beta = epilogue == EpilogueMode::AddBeforeRound;
    let (n, k) = (spec.out_features, spec.in_features);
    match &spec.encoding {
        LinearEncoding::TelaW4A8 { .. } => {}
        LinearEncoding::Int8ConvRot { .. } => {
            let out_code = act_dtype.gemm_code();
            // Never read: a probed launch returns before it touches its arguments.
            let p = std::ptr::NonNull::<u8>::dangling().as_ptr() as *mut c_void;
            let stream = backend.compute_stream();
            let bytes = cutlass_int8_workspace_bytes(backend, m, n, k, out_code, || unsafe {
                launch_cutlass_int8_dequant(
                    p, p, p, p, p, p, m as i64, n as i64, k as i64, out_code, stream,
                );
                launch_cutlass_int8_dequant_residual(
                    p, p, p, p, p, p, p, p, m as i64, n as i64, k as i64, out_code, stream,
                );
            });
            if bytes > (32 << 20) {
                backend.kernel_workspace(bytes)?;
            }
        }
        LinearEncoding::MixedSiblings { parts } => {
            for part in parts {
                reserve_linear_kernel_scratch_for_epilogue(
                    backend, &part.spec, m, act_dtype, epilogue,
                )?;
            }
        }
        LinearEncoding::Dense { bias_off, .. } => {
            if needs_f32_beta && bias_off.is_some() && act_dtype == DType::BF16 && n > 0 {
                let bias_bytes = (n * 4 + 255) & !255;
                let need = bias_bytes + f32_product_rows(m, n) * n * 4;
                backend.kernel_workspace(need)?;
            }
        }
        LinearEncoding::Fp8E4M3 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::MxFp8 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::NvFp4 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::W4A8ConvRot {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::Gguf {
            bias_f32_off,
            bias_out_off,
            ..
        } => {
            if needs_f32_beta
                && (bias_f32_off.is_some() || bias_out_off.is_some())
                && act_dtype == DType::BF16
                && n > 0
            {
                let bias_bytes = (n * 4 + 255) & !255;
                let need = bias_bytes + f32_product_rows(m, n) * n * 4;
                backend.kernel_workspace(need)?;
            }
        }
    }
    Ok(())
}

/// Ensures `backend.kernel_workspace` has enough FP32 product scratch for `AddBeforeRound`
/// (e.g. when dynamic bypass LoRA hooks are attached to a biased layer with `out_features` rows).
#[inline]
pub(crate) fn ensure_f32_beta_scratch(backend: &CudaBackend, out_features: usize) -> Result<()> {
    if out_features == 0 {
        return Ok(());
    }
    let bias_bytes = (out_features * 4 + 255) & !255;
    let need = bias_bytes + BIAS_BEFORE_ROUND_BYTES.max(out_features * 4);
    if backend.kernel_workspace_mapped_bytes() < need && !backend.is_capturing_graph() {
        backend.kernel_workspace(need)?;
    }
    Ok(())
}

/// Automatically records `row_tile_scratch` bounds and reserves any `> 32 MiB` CUTLASS Stream-K
/// `kernel_workspace` required by `shapes` (`(out_features, in_features, flags)` collected during
/// `pack_linear`) before a pass or CUDA Graph capture begins.
pub(crate) fn ensure_packed_linear_scratch(
    backend: &CudaBackend,
    shapes: &[(u32, u32, u8)],
) -> Result<()> {
    let mut max_ws_need = 0usize;
    let p = std::ptr::NonNull::<u8>::dangling().as_ptr() as *mut c_void;
    let stream = backend.compute_stream();
    for &(out_u32, in_u32, flags) in shapes {
        let n = out_u32 as usize;
        let k = in_u32 as usize;
        if (flags & 4) != 0 && n > 0 {
            // `16384` rows saturates `ROW_TILE_OUTPUT_BYTES` (`64 MiB`), giving the steady upper
            // bound before pass 0 even when pass 0 starts directly in `by_op` row-tile mode.
            backend.note_row_tile_scratch(row_tile_scratch_bytes(16384, n));
        }
        if (flags & 1) != 0 && n > 0 && k > 0 {
            for m in [1usize, 16, 64, 256, 1024, 4096, 16384] {
                let bytes = cutlass_int8_workspace_bytes(
                    backend,
                    m,
                    n,
                    k,
                    DType::BF16.gemm_code(),
                    || unsafe {
                        launch_cutlass_int8_dequant(
                            p, p, p, p, p, p, m as i64, n as i64, k as i64, 2, stream,
                        );
                        launch_cutlass_int8_dequant_residual(
                            p, p, p, p, p, p, p, p, m as i64, n as i64, k as i64, 2, stream,
                        );
                    },
                );
                if bytes > (32 << 20) {
                    max_ws_need = max_ws_need.max(bytes);
                }
            }
        }
    }
    if max_ws_need > backend.kernel_workspace_mapped_bytes() && !backend.is_capturing_graph() {
        backend.kernel_workspace(max_ws_need)?;
    }
    Ok(())
}

/// Tells the backend the kernel workspace `spec` would need at `m` rows if its weight
/// matrix had to be read in row tiles, as `exec_linear` does when it runs the layer. A
/// model calls this for its layers before the first pass of a shape, so that a pass which
/// starts in row tiles has its scratch mapped before it begins, while weights can still
/// give way, and not part way through.
pub fn note_linear_row_tile_scratch(backend: &CudaBackend, spec: &LinearSpec, m: usize) {
    if spec.reads_weight_in_row_tiles() {
        backend.note_row_tile_scratch(row_tile_scratch_bytes(m, spec.out_features));
    }
}

/// The most of an output one row tile of a weight matrix is multiplied into before it is
/// copied to its columns. A tile is as many weight rows as the ring holds, but no more than
/// fill this: at a level where a matrix does not fit the ring, a tile of the output as wide
/// as the ring allows would take several times the ring.
const ROW_TILE_OUTPUT_BYTES: usize = 64 << 20;

/// An upper bound of the kernel workspace `exec_linear_row_tiles` takes for `m` rows of
/// `n` outputs: the kernel's own scratch, a tile of the output, and per-row parts.
fn row_tile_scratch_bytes(m: usize, n: usize) -> usize {
    (64 << 20) + ROW_TILE_OUTPUT_BYTES.max(m * 16 * 2).min(m * n * 2) + 4096 + 2 * (n * 4 + 4096)
}

// Output row tiling does not change the input width or its quantization.
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_convrot_input(
    x: *const c_void,
    m: usize,
    k: usize,
    group_size: usize,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    scratch: &LinearScratch,
    stream: *mut c_void,
) -> Result<()> {
    let quantize = match act_dtype {
        DType::BF16 => dk_hadamard_quant_int8_bf16,
        DType::F16 => dk_hadamard_quant_int8_f16,
        other => bail!("Int8ConvRot unsupported activation dtype {other:?}"),
    };
    if group_size == 256 && k % 256 == 0 && k <= 16384 {
        let ck_act = match input_act {
            InputAct::None => 0,
            InputAct::GeluTanh => 1,
            InputAct::SwiGlu => 2,
            InputAct::RmsNorm => 3,
        };
        launch_quantize_int8_rowwise_convrot64_kernel(
            x, scratch.q_act_i8.cast(), scratch.row_scales.cast(), m as i64, k as i64,
            256, act_dtype.gemm_code(), false, ck_act, 0, rms_w_ptr, rms_eps, stream,
        );
    } else {
        quantize(
            x, rms_w_ptr, scratch.q_act_i8, scratch.row_scales, m as i64, k as i64,
            group_size as i32, input_act as i32, rms_eps, stream,
        );
    }
    Ok(())
}

/// Runs a linear layer whose weight matrix is larger than the device memory it is streamed
/// through, `at_once` bytes of the matrix at a time: each run of output rows is announced,
/// multiplied into a tile of the output, and the tile copied into its columns. The tile and
/// the small per-row parts of the operation are staged in the backend's kernel workspace.
/// The output is assembled where the layer's ordinary path puts it: in `out` when there is
/// no epilogue, else in the caller's activation scratch, and the epilogue runs once on it.
#[allow(clippy::too_many_arguments)]
unsafe fn exec_linear_row_tiles(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base_u8: *const u8,
    x: *const c_void,
    m: usize,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    scratch: &LinearScratch,
    at_once: usize,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    if !matches!(act_dtype, DType::BF16 | DType::F16) || !spec.reads_weight_in_row_tiles() {
        bail!(
            "a {n} x {k} weight matrix does not fit the device memory left for streaming weights, and this layer cannot be run in row tiles"
        );
    }
    let elem = act_dtype.byte_size();
    let align = |b: usize| (b + 4095) & !4095;
    // Bytes of one weight row, and what else of the operation a tile needs, by row.
    let (w_ptr, row_bytes, parts): (*const u8, usize, [Option<(*const u8, usize)>; 2]) =
        match &spec.encoding {
            LinearEncoding::Int8ConvRot {
                w_off,
                scale_off,
                bias_out_off,
                ..
            } => (
                base_u8.add(*w_off),
                k,
                [
                    Some((base_u8.add(*scale_off), 4)),
                    bias_out_off.map(|o| (base_u8.add(o), elem)),
                ],
            ),
            LinearEncoding::Dense {
                dtype,
                w_off,
                bias_off,
            } if *dtype == act_dtype => (
                base_u8.add(*w_off),
                k * elem,
                [bias_off.map(|o| (base_u8.add(o), elem)), None],
            ),
            _ => bail!("this layer cannot be run in row tiles at activation type {act_dtype:?}"),
        };
    let tile_n = ((at_once / row_bytes) & !15)
        .min((ROW_TILE_OUTPUT_BYTES / (m * elem).max(1)).max(16) & !15)
        .min(n);
    if tile_n == 0 {
        bail!(
            "16 rows of a {n} x {k} weight matrix do not fit the {} MiB of device memory left for streaming weights",
            at_once >> 20
        );
    }
    let is_int8 = matches!(&spec.encoding, LinearEncoding::Int8ConvRot { .. });
    let out_code = act_dtype.gemm_code();
    // The kernel workspace: the fused kernel's own scratch, one tile of the output, and the
    // per-row parts.
    let kernel_bytes = if is_int8 {
        align(
            dinkster_kernels::cutlass_workspace_bytes(|| {
                // The last tile is shorter and the kernel may pick another configuration.
                for rows in [tile_n, n % tile_n] {
                    if rows == 0 {
                        continue;
                    }
                    launch_cutlass_int8_dequant(
                        scratch.q_act_i8 as *const c_void,
                        w_ptr as *const c_void,
                        scratch.row_scales as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        out,
                        m as i64,
                        rows as i64,
                        k as i64,
                        out_code,
                        stream,
                    );
                    if epilogue == EpilogueMode::AddBeforeRound {
                        launch_cutlass_int8_dequant_residual(
                            scratch.q_act_i8 as *const c_void,
                            w_ptr as *const c_void,
                            scratch.row_scales as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            out,
                            out,
                            m as i64,
                            rows as i64,
                            k as i64,
                            out_code,
                            stream,
                        );
                    }
                }
            })
            .max(4096),
        )
    } else {
        0
    };
    let off_tile = kernel_bytes;
    let mut off_parts = [off_tile + align(m * tile_n * elem); 2];
    off_parts[1] = off_parts[0] + align(n * parts[0].map_or(0, |p| p.1));
    let off_f32 = off_parts[1] + align(n * parts[1].map_or(0, |p| p.1));
    // A dense tile with a bias that adds before rounding sums in FP32 (`gemm_float_beta`).
    let f32_bytes = if epilogue == EpilogueMode::AddBeforeRound && !is_int8 && parts[0].is_some() {
        align(tile_n * 4) + f32_product_rows(m, tile_n) * tile_n * 4
    } else {
        0
    };
    let total = off_f32 + f32_bytes;
    let (ws, _) = backend.kernel_workspace(total)?;
    let ws = ws as *mut u8;
    let tile = ws.add(off_tile) as *mut c_void;
    let mut staged = [std::ptr::null::<u8>(); 2];
    for (j, part) in parts.iter().enumerate() {
        if let Some((ptr, per_row)) = *part {
            crate::weight_bytes_in_use(ptr as *const c_void, n * per_row, stream)?;
            let dst = ws.add(off_parts[j]);
            dinkster_hal::d2d_copy_async(
                dst as *mut c_void,
                ptr as *const c_void,
                n * per_row,
                stream,
            )?;
            staged[j] = dst;
        }
    }

    let x_eff = if is_int8 {
        let LinearEncoding::Int8ConvRot { group_size, .. } = &spec.encoding else {
            unreachable!()
        };
        quantize_convrot_input(
            x, m, k, *group_size, act_dtype, input_act, rms_w_ptr, rms_eps, scratch, stream,
        )?;
        dk_set_cutlass_workspace(ws as *mut c_void, kernel_bytes);
        (std::ptr::null(), 0)
    } else {
        eval_dense_input_act_into(
            x,
            m,
            k,
            act_dtype,
            input_act,
            rms_w_ptr,
            rms_eps,
            scratch.act_buf,
            stream,
        )?
    };
    let (x_eff, act_used) = x_eff;
    let (whole, beta, post) = gemm_target(
        epilogue,
        residual_in_out,
        out,
        (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
        m * n * elem,
        stream,
    )?;

    let mut r0 = 0usize;
    while r0 < n {
        let rn = (n - r0).min(tile_n);
        let w_tile = w_ptr.add(r0 * row_bytes) as *const c_void;
        crate::weight_bytes_in_use(w_tile, rn * row_bytes, stream)?;
        let staged_sc_mut = if is_int8 && parts[0].is_some() {
            staged[0].add(r0 * 4) as *mut f32
        } else {
            std::ptr::null_mut()
        };
        crate::merge_weight_row_tile_on_arrival(
            w_ptr as *const c_void,
            r0,
            rn,
            staged_sc_mut,
            stream,
        )?;
        let part_at = |j: usize| -> *const c_void {
            match parts[j] {
                Some((_, per_row)) => staged[j].add(r0 * per_row) as *const c_void,
                None => std::ptr::null(),
            }
        };
        if beta != 0.0 {
            load_column_tile(whole, m, n, r0, rn, tile, stream);
        }
        if is_int8 {
            let ran = if beta != 0.0 {
                launch_cutlass_int8_dequant_residual(
                    scratch.q_act_i8 as *const c_void,
                    w_tile,
                    scratch.row_scales as *const c_void,
                    part_at(0),
                    part_at(1),
                    std::ptr::null(),
                    tile,
                    tile,
                    m as i64,
                    rn as i64,
                    k as i64,
                    out_code,
                    stream,
                )
            } else {
                launch_cutlass_int8_dequant(
                    scratch.q_act_i8 as *const c_void,
                    w_tile,
                    scratch.row_scales as *const c_void,
                    part_at(0),
                    part_at(1),
                    tile,
                    m as i64,
                    rn as i64,
                    k as i64,
                    out_code,
                    stream,
                )
            };
            if !ran {
                bail!("the fused int8 kernel refused a tile of {rn} rows");
            }
        } else {
            gemm_round_once(
                backend,
                x_eff,
                w_tile,
                part_at(0),
                tile,
                m,
                rn,
                k,
                act_dtype,
                beta,
                Some((ws.add(off_f32) as *mut c_void, total - off_f32)),
            )?;
        }
        dk_copy_2d_strided_bf16(
            tile as *const c_void,
            (m * rn) as i64,
            rn as i64,
            (whole as *mut u8).add(r0 * elem) as *mut c_void,
            (m * n) as i64,
            n as i64,
            1,
            m as i32,
            rn as i32,
            stream,
        );
        r0 += rn;
    }
    crate::finish_weight_row_tiles_on_arrival(w_ptr as *const c_void);
    apply_post_gemm_epilogue(
        whole as *const c_void,
        m,
        n,
        act_dtype,
        post,
        residual_in_out,
        gate_or_scale,
        seg_ids,
        out,
        stream,
    )
}

/// Bytes of a weight tile and of an output tile a layer over FP32 activations stages in
/// `LinearScratch::c_i32`, the weight tile first. Every engine gives `c_i32` at least twice this.
const F32_ACTS_TILE_BYTES: usize = 24 << 20;

/// Bytes `LinearScratch::c_i32` and `LinearScratch::act_buf` hold for layers over FP32
/// activations of at most `m` rows, `max_k` inputs and `max_n` outputs.
pub fn linear_f32_acts_scratch_bytes(m: usize, max_k: usize, max_n: usize) -> (usize, usize) {
    (
        2 * F32_ACTS_TILE_BYTES,
        ((m * max_k * 4 + 255) & !255) + max_n * 4,
    )
}

/// How a product over FP32 activations reads its input where the backend multiplies two
/// matrices of 16-bit floats only. The sums and the output are FP32 either way, and a backend
/// that multiplies FP32 by BF16 reads the input whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32ProductInput {
    /// To 16 significant bits, as two BF16 matrices and two products.
    Exact,
    /// As one matrix of 16-bit floats for one product. Over BF16 weights that is the input
    /// rounded to BF16, as llama.cpp's CUDA backend reads it. GGUF blocks are decoded to
    /// FP16, which keeps three more bits of a weight than BF16, and the input is FP16 too,
    /// each row times a power of two that keeps it inside FP16 whatever its size.
    RoundedTo16Bits,
}

/// The input of a product over FP32 activations after its prologue: the matrix itself where
/// the backend multiplies FP32 by BF16, else two BF16 matrices that sum to it, the one it
/// rounds to, or an FP16 matrix with what each row's products are to be multiplied by.
#[derive(Clone, Copy)]
enum F32Input {
    Whole(*const f32),
    Halves(*const c_void, *const c_void),
    Rounded(*const c_void),
    ScaledF16(*const c_void, *const f32),
}

/// Whether every row of `spec`'s weights is a GGUF block, decoded a tile at a time to FP16 as
/// readily as to BF16.
fn every_row_is_gguf_blocks(spec: &LinearSpec) -> bool {
    match &spec.encoding {
        LinearEncoding::Gguf { .. } => true,
        LinearEncoding::MixedSiblings { parts } => parts.iter().all(|p| every_row_is_gguf_blocks(&p.spec)),
        _ => false,
    }
}

/// `c[m, n] = x @ w^T + beta * c (+ bias)` in FP32, with `w` a BF16 `[n, k]` matrix. Two BF16
/// halves of `x` go through the tensor cores one after the other and are summed in FP32.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f32_input(
    backend: &CudaBackend,
    x: F32Input,
    w_bf16: *const c_void,
    bias_f32: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    beta: f32,
) -> Result<()> {
    dinkster_kernels::trace::mark("gemm_f32_input");
    match x {
        F32Input::Whole(x) => backend.gemm_f32_bf16w_raw(x, w_bf16, bias_f32, c, m, n, k, 1.0, beta),
        F32Input::Halves(hi, lo) => {
            backend.gemm_bf16_f32_raw(hi, w_bf16, bias_f32, c, m, n, k, 1.0, beta)?;
            backend.gemm_bf16_f32_raw(lo, w_bf16, std::ptr::null(), c, m, n, k, 1.0, 1.0)
        }
        F32Input::Rounded(x) => backend.gemm_bf16_f32_raw(x, w_bf16, bias_f32, c, m, n, k, 1.0, beta),
        F32Input::ScaledF16(..) => bail!("an FP16 input is multiplied a tile of outputs at a time"),
    }
}

/// Copies `cols` FP32 columns of each of `m` rows between a `[m, src_n]` matrix from column
/// `src_c0` and a `[m, dst_n]` matrix from column `dst_c0`.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_f32_columns(
    src: *const f32,
    src_n: usize,
    src_c0: usize,
    dst: *mut f32,
    dst_n: usize,
    dst_c0: usize,
    m: usize,
    cols: usize,
    stream: *mut c_void,
) {
    // An FP32 value is copied as two 16-bit ones.
    dk_copy_2d_strided_bf16(
        src.add(src_c0) as *const c_void,
        (m * src_n * 2) as i64,
        (src_n * 2) as i64,
        dst.add(dst_c0) as *mut c_void,
        (m * dst_n * 2) as i64,
        (dst_n * 2) as i64,
        1,
        m as i32,
        (cols * 2) as i32,
        stream,
    );
}

/// Whether `exec_linear` runs `spec` over FP32 activations: its weights are BF16 or are
/// decoded a tile at a time to BF16 without a correction term on the side.
pub fn linear_runs_over_f32_activations(spec: &LinearSpec) -> bool {
    match &spec.encoding {
        LinearEncoding::Dense { dtype, .. } => matches!(dtype, DType::BF16 | DType::F32),
        LinearEncoding::NvFp4 { svd, .. } => svd.is_none(),
        LinearEncoding::Gguf { .. } => true,
        LinearEncoding::MixedSiblings { parts } => {
            parts.iter().all(|p| linear_runs_over_f32_activations(&p.spec))
        }
        _ => false,
    }
}

/// `whole[:, c0..c0 + n] = x @ W^T + beta * whole[:, c0..c0 + n] (+ bias)` for the `[m, n_whole]`
/// FP32 matrix `whole` and one spec's weights, a tile of weight rows at a time when the
/// matrix is streamed or decoded. `bias_scratch` holds `n` FP32 values.
#[allow(clippy::too_many_arguments)]
unsafe fn f32_product_into_columns(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base_u8: *const u8,
    x: F32Input,
    m: usize,
    whole: *mut f32,
    n_whole: usize,
    c0: usize,
    beta: f32,
    scratch: &LinearScratch,
    bias_scratch: *mut f32,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    if let LinearEncoding::MixedSiblings { parts } = &spec.encoding {
        for part in parts {
            f32_product_into_columns(
                backend,
                &part.spec,
                base_u8,
                x,
                m,
                whole,
                n_whole,
                c0 + part.col_offset,
                beta,
                scratch,
                bias_scratch,
            )?;
        }
        return Ok(());
    }

    let mut at_once = None;
    if let Some(w_off) = spec.weight_offset() {
        let w = base_u8.add(w_off) as *const c_void;
        at_once = crate::weights_at_once(w);
        if at_once.is_none() {
            crate::weights_in_use(w, stream)?;
        }
    }
    let w_tile_buf = scratch.c_i32 as *mut c_void;
    let out_tile = (scratch.c_i32 as *mut u8).add(F32_ACTS_TILE_BYTES) as *mut f32;
    // A BF16 bias as FP32, read once it is announced.
    let bias_as_f32 = |ptr: *const c_void| -> Result<*const f32> {
        if at_once.is_some() {
            crate::weight_bytes_in_use(ptr, n * 2, stream)?;
        }
        dinkster_kernels::dk_cast_bf16_to_f32(ptr, bias_scratch, n as i64, stream);
        Ok(bias_scratch as *const f32)
    };
    let quantized_bias = |f32_off: &Option<usize>, out_off: &Option<usize>| -> Result<*const f32> {
        match (f32_off, out_off) {
            (Some(o), _) => Ok(base_u8.add(*o) as *const f32),
            (None, Some(o)) => bias_as_f32(base_u8.add(*o) as *const c_void),
            (None, None) => Ok(std::ptr::null()),
        }
    };

    // Where the weight rows `[r0, r0 + rn)` are as BF16, the most rows at once, and the bias.
    enum Rows {
        Dense(*const u8),
        NvFp4(*const u8, *const u8, *const f32),
        Gguf(*const u8, u32),
    }
    let (rows, rows_at_once, bias): (Rows, usize, *const f32) = match &spec.encoding {
        LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        } => {
            let bias = match bias_off {
                Some(o) => bias_as_f32(base_u8.add(*o) as *const c_void)?,
                None => std::ptr::null(),
            };
            let at = match at_once {
                Some(bytes) => (bytes / (k * 2)) & !15,
                None => n,
            };
            (Rows::Dense(base_u8.add(*w_off)), at, bias)
        }
        LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            bias_f32_off,
            bias_out_off,
            svd: None,
            ..
        } if at_once.is_none() => (
            Rows::NvFp4(
                base_u8.add(*w_fp4_off),
                base_u8.add(*sfb_ue4m3_off),
                base_u8.add(*w_scale2_f32_off) as *const f32,
            ),
            if n * k * 2 <= F32_ACTS_TILE_BYTES { n } else { ((F32_ACTS_TILE_BYTES / (k * 2)) & !15).max(16) },
            quantized_bias(bias_f32_off, bias_out_off)?,
        ),
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_f32_off,
            bias_out_off,
        } if at_once.is_none() => (
            Rows::Gguf(base_u8.add(*w_blocks_off), *ggml_type),
            if n * k * 2 <= F32_ACTS_TILE_BYTES { n } else { ((F32_ACTS_TILE_BYTES / (k * 2)) & !15).max(16) },
            quantized_bias(bias_f32_off, bias_out_off)?,
        ),
        other => bail!(
            "a {n} x {k} layer of this encoding does not run over FP32 activations{}: {other:?}",
            if at_once.is_some() { " in row tiles" } else { "" }
        ),
    };
    // Where the backend multiplies weights it decodes on the thread that uses them, the
    // decoded rows are neither rounded to BF16 nor written to a tile first.
    if let (Rows::Gguf(w, ggml_type), F32Input::Whole(x)) = (&rows, x) {
        if dinkster_kernels::dk_gguf_gemm_f32(
            x,
            *w,
            *ggml_type,
            bias,
            whole.add(c0),
            n_whole as i64,
            m as i64,
            n as i64,
            k as i64,
            beta,
            stream,
        ) {
            return Ok(());
        }
    }
    if rows_at_once == 0 {
        bail!(
            "16 rows of a {n} x {k} weight matrix do not fit the {} MiB of device memory left for streaming weights",
            at_once.unwrap_or(0) >> 20
        );
    }
    // An FP16 input with a scale per row is multiplied by FP16 weights into the output tile,
    // and the tile is scaled into place.
    let scaled_f16 = match x {
        F32Input::ScaledF16(x, row_scale) => Some((x, row_scale)),
        _ => None,
    };
    if scaled_f16.is_some() && !matches!(rows, Rows::Gguf(..)) {
        bail!("only GGUF blocks are multiplied by an FP16 input");
    }
    let w_tile_code = if scaled_f16.is_some() { DType::F16 } else { DType::BF16 }.gemm_code();
    let straight = scaled_f16.is_none() && rows_at_once >= n && c0 == 0 && n == n_whole;
    let tile_n = if straight {
        n
    } else {
        rows_at_once.min(((F32_ACTS_TILE_BYTES / (m * 4)) & !15).max(16)).min(n)
    };
    if !straight && m * tile_n * 4 > F32_ACTS_TILE_BYTES {
        bail!("{m} rows of FP32 activations are too many for a tile of 16 outputs");
    }

    let mut r0 = 0usize;
    while r0 < n {
        let rn = (n - r0).min(tile_n);
        let w_tile = match rows {
            Rows::Dense(w) => {
                let tile = w.add(r0 * k * 2) as *const c_void;
                if at_once.is_some() {
                    crate::weight_bytes_in_use(tile, rn * k * 2, stream)?;
                    crate::merge_weight_row_tile_on_arrival(
                        w as *const c_void,
                        r0,
                        rn,
                        std::ptr::null_mut(),
                        stream,
                    )?;
                }
                tile
            }
            Rows::NvFp4(w, sfb, s2) => {
                dk_nvfp4_dequant_tile(
                    w,
                    sfb,
                    s2,
                    w_tile_buf,
                    w_tile_code,
                    r0 as i64,
                    rn as i64,
                    k as i64,
                    stream,
                );
                w_tile_buf as *const c_void
            }
            Rows::Gguf(w, ggml_type) => {
                if !dk_gguf_dequant_tile(
                    w,
                    ggml_type,
                    w_tile_buf,
                    w_tile_code,
                    r0 as i64,
                    rn as i64,
                    k as i64,
                    stream,
                ) {
                    bail!("dk_gguf_dequant_tile failed for ggml_type={ggml_type}, r0={r0}, rn={rn}, K={k}");
                }
                w_tile_buf as *const c_void
            }
        };
        let bias_tile = if bias.is_null() { bias } else { bias.add(r0) };
        if let Some((x_f16, row_scale)) = scaled_f16 {
            dinkster_kernels::trace::mark("gemm_f32_input");
            backend.gemm_f16_f32_raw(x_f16, w_tile, std::ptr::null(), out_tile, m, rn, k, 1.0, 0.0)?;
            dinkster_kernels::dk_scale_rows_add_f32(
                out_tile,
                row_scale,
                bias_tile,
                whole.add(c0 + r0),
                n_whole as i64,
                m as i64,
                rn as i64,
                beta,
                stream,
            );
        } else if straight {
            gemm_f32_input(backend, x, w_tile, bias_tile, whole, m, n, k, beta)?;
        } else {
            if beta != 0.0 {
                copy_f32_columns(whole, n_whole, c0 + r0, out_tile, rn, 0, m, rn, stream);
            }
            gemm_f32_input(backend, x, w_tile, bias_tile, out_tile, m, rn, k, beta)?;
            copy_f32_columns(out_tile, rn, 0, whole, n_whole, c0 + r0, m, rn, stream);
        }
        r0 += rn;
    }
    if let (Rows::Dense(w), Some(_)) = (&rows, at_once) {
        crate::finish_weight_row_tiles_on_arrival(*w as *const c_void);
    }
    Ok(())
}

/// `exec_linear` over FP32 activations: `x`, `out` and the residual are FP32, the weights stay
/// as the checkpoint has them, and nothing between the input and the output is rounded to 16
/// bits but the weights a quantized encoding decodes. The prologue runs in FP32; on a GPU the
/// product then takes its input as two BF16 halves through the tensor cores and sums them in
/// FP32, or under `F32ProductInput::RoundedTo16Bits` takes it as one matrix of 16-bit floats.
/// `linear_f32_acts_scratch_bytes` sizes `act_buf` and `c_i32`.
#[allow(clippy::too_many_arguments)]
unsafe fn exec_linear_f32_acts(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base_u8: *const u8,
    x: *const c_void,
    m: usize,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    out: *mut c_void,
    scratch: &LinearScratch,
    product_input: F32ProductInput,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    let act_mode = match input_act {
        InputAct::None => 0,
        InputAct::GeluTanh => 1,
        InputAct::SwiGlu => 2,
        InputAct::RmsNorm => 3,
    };
    if let LinearEncoding::W4A8ConvRot {
        bits: bits @ (3 | 5 | 6), group_size, convrot_groupsize: 256,
        w_q4_off, s_rel_e4m3_off, s_channel_f32_off, codebook_f32_off,
        bias_f32_off, svd: None, ..
    } = spec.encoding {
        if k > 16384 || (input_act == InputAct::RmsNorm && rms_w_ptr.is_null()) {
            bail!("Unsupported FP32 ConvRot input for W{bits}A8 at K={k}");
        }
        let residual = match epilogue {
            EpilogueMode::None => std::ptr::null(),
            EpilogueMode::AddResidual | EpilogueMode::AddBeforeRound => residual_in_out.cast_const(),
            other => bail!("a layer over FP32 activations has no {other:?} epilogue"),
        };
        let weight = base_u8.add(w_q4_off);
        crate::weights_in_use(weight.cast(), stream)?;
        // FP32 callers reserve a product tile, not necessarily a whole sequence of INT8 rows.
        // Keep the quantized rows and their scales together inside that tile.
        let tile = F32_ACTS_TILE_BYTES / (k + 4);
        let codes = scratch.c_i32.cast::<i8>();
        let scales = codes.add(tile.min(m) * k).cast::<f32>();
        let stride = if input_act == InputAct::SwiGlu { 2 * k } else { k };
        for start in (0..m).step_by(tile) {
            let count = tile.min(m - start) as i64;
            launch_quantize_int8_rowwise_convrot64_kernel(
                x.cast::<f32>().add(start * stride).cast(), codes.cast(), scales.cast(),
                count, k as i64, 256, DType::F32.gemm_code(), false, act_mode, 0,
                rms_w_ptr, rms_eps, stream,
            );
            dinkster_kernels::dk_grouped_int8_mma(
                codes, scales, weight, base_u8.add(s_rel_e4m3_off), base_u8.add(s_channel_f32_off).cast(),
                codebook_f32_off.map_or(std::ptr::null(), |o| base_u8.add(o).cast()),
                bias_f32_off.map_or(std::ptr::null(), |o| base_u8.add(o).cast()),
                if residual.is_null() { residual } else { residual.cast::<f32>().add(start * n).cast() },
                std::ptr::null(), std::ptr::null(), out.cast::<f32>().add(start * n).cast(),
                DType::F32.gemm_code(), count, n as i64, k as i64, group_size as i32, bits as i32,
                epilogue as i32, std::ptr::null_mut(), 0, stream,
            )?;
        }
        return Ok(());
    }
    // An AWQ checkpoint scales each input column before its 4-bit product.
    let col_scale = match &spec.encoding {
        LinearEncoding::NvFp4 {
            pre_quant_scale_off: Some(o),
            ..
        } => {
            // The activation kernel reads these BF16 scales before the product pages in its weights.
            let scale = base_u8.add(*o) as *const c_void;
            crate::weight_bytes_in_use(scale, k * 2, stream)?;
            scale
        }
        LinearEncoding::MixedSiblings { parts }
            if parts.iter().any(|p| {
                matches!(
                    &p.spec.encoding,
                    LinearEncoding::NvFp4 {
                        pre_quant_scale_off: Some(_),
                        ..
                    }
                )
            }) =>
        {
            bail!("sibling layers with a scale per input column of their own do not run over FP32 activations")
        }
        _ => std::ptr::null(),
    };
    let x = x as *const f32;
    let input_bytes = (m * k * 4 + 255) & !255;
    let input = if backend.multiplies_f32_by_bf16() {
        if act_mode == 0 && col_scale.is_null() {
            F32Input::Whole(x)
        } else {
            let buf = scratch.act_buf as *mut f32;
            dinkster_kernels::dk_act_f32_split(
                x,
                rms_w_ptr,
                col_scale,
                buf,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                m as i64,
                k as i64,
                act_mode,
                rms_eps,
                stream,
            );
            F32Input::Whole(buf)
        }
    } else if product_input == F32ProductInput::RoundedTo16Bits
        && backend.multiplies_f16_into_f32()
        && every_row_is_gguf_blocks(spec)
    {
        // The FP16 matrix, then a scale for each row, in the room an FP32 matrix would take.
        let x_f16 = scratch.act_buf;
        let row_scale = (scratch.act_buf as *mut u8).add((m * k * 2 + 3) & !3) as *mut f32;
        dinkster_kernels::dk_act_f32_to_scaled_f16(
            x,
            rms_w_ptr,
            col_scale,
            x_f16,
            row_scale,
            m as i64,
            k as i64,
            act_mode,
            rms_eps,
            stream,
        );
        F32Input::ScaledF16(x_f16 as *const c_void, row_scale as *const f32)
    } else {
        let hi = scratch.act_buf;
        let lo = match product_input {
            F32ProductInput::Exact => (scratch.act_buf as *mut u8).add(m * k * 2) as *mut c_void,
            F32ProductInput::RoundedTo16Bits => std::ptr::null_mut(),
        };
        dinkster_kernels::dk_act_f32_split(
            x,
            rms_w_ptr,
            col_scale,
            std::ptr::null_mut(),
            hi,
            lo,
            m as i64,
            k as i64,
            act_mode,
            rms_eps,
            stream,
        );
        if lo.is_null() {
            F32Input::Rounded(hi as *const c_void)
        } else {
            F32Input::Halves(hi as *const c_void, lo as *const c_void)
        }
    };
    let beta = match epilogue {
        EpilogueMode::None => 0.0,
        EpilogueMode::AddResidual | EpilogueMode::AddBeforeRound => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * 4, stream)?;
            }
            1.0
        }
        other => bail!("a layer over FP32 activations has no {other:?} epilogue"),
    };
    f32_product_into_columns(
        backend,
        spec,
        base_u8,
        input,
        m,
        out as *mut f32,
        n,
        0,
        beta,
        scratch,
        (scratch.act_buf as *mut u8).add(input_bytes) as *mut f32,
    )
}

/// `exec_linear` of a layer whose weights are not FP32, over FP32 activations and an FP32
/// residual, with the caller's choice of how the product reads its input.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_over_f32(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    m: usize,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    out: *mut c_void,
    scratch: &LinearScratch,
    product_input: F32ProductInput,
) -> Result<()> {
    if matches!(
        &spec.encoding,
        LinearEncoding::Dense {
            dtype: DType::F32,
            ..
        }
    ) {
        bail!("a layer of FP32 weights runs through exec_linear");
    }
    exec_linear_f32_acts(
        backend,
        spec,
        blob_gpu_base as *const u8,
        x,
        m,
        input_act,
        rms_w_ptr,
        rms_eps,
        epilogue,
        residual_in_out,
        out,
        scratch,
        product_input,
    )
}

thread_local! {
    /// What `cutlass_int8_workspace_bytes` has found, by shape and output type.
    static CUTLASS_INT8_WORKSPACE: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize, i32), usize>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Bytes of scratch memory the fused int8 kernels ask for at this shape on `backend`'s
/// device. `launches` makes the launches in question; it runs once per shape and device and
/// queues no work.
fn cutlass_int8_workspace_bytes(
    backend: &CudaBackend,
    m: usize,
    n: usize,
    k: usize,
    out_code: i32,
    launches: impl FnOnce(),
) -> usize {
    // Only the CUDA kernels answer without launching.
    if dinkster_hal::active_thread_backend_kind() != dinkster_hal::BackendKind::Cuda {
        return 0;
    }
    let key = (backend.device_ordinal(), m, n, k, out_code);
    if let Some(bytes) = CUTLASS_INT8_WORKSPACE.with(|c| c.borrow().get(&key).copied()) {
        return bytes;
    }
    let bytes = dinkster_kernels::cutlass_workspace_bytes(launches);
    CUTLASS_INT8_WORKSPACE.with(|c| c.borrow_mut().insert(key, bytes));
    bytes
}

/// Executes any `LinearSpec` (INT8 ConvRot OR Dense BF16/FP16/FP32) with fused input activation
/// (`None`, `SwiGlu`, `RmsNorm`) and fused residual epilogue (`None`, `SegmentedGate`, `ChannelScale`, `AddResidual`,
/// `UniformGateBf16`, `AddBeforeRound`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    m: impl Into<LinearRows>,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void, // read when epilogue != None, written if out == residual_in_out
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    exec_linear_rows(
        backend, spec, blob_gpu_base, x, m.into(), act_dtype, input_act, rms_w_ptr, rms_eps, epilogue,
        residual_in_out, gate_or_scale, seg_ids, out, &LinearWorkspace { scratch, available_bytes: 0 },
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_with_workspace(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    m: impl Into<LinearRows>,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    workspace: &LinearWorkspace<'_>,
) -> Result<()> {
    exec_linear_rows(
        backend, spec, blob_gpu_base, x, m.into(), act_dtype, input_act, rms_w_ptr, rms_eps, epilogue,
        residual_in_out, gate_or_scale, seg_ids, out, workspace,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn exec_linear_rows(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    rows: LinearRows,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    workspace: &LinearWorkspace<'_>,
) -> Result<()> {
    let m = rows.rows;
    let scratch = workspace.scratch;
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    let base_u8 = blob_gpu_base as *const u8;
    if act_dtype == DType::F32
        && !matches!(
            &spec.encoding,
            LinearEncoding::Dense {
                dtype: DType::F32,
                ..
            }
        )
    {
        return exec_linear_f32_acts(
            backend,
            spec,
            base_u8,
            x,
            m,
            input_act,
            rms_w_ptr,
            rms_eps,
            epilogue,
            residual_in_out,
            out,
            scratch,
            F32ProductInput::Exact,
        );
    }
    // Set when the weight matrix is larger than the device memory it is streamed through:
    // the bytes of it that can be read at once.
    let mut at_once = None;
    if let Some(w_off) = spec.weight_offset() {
        let w = base_u8.add(w_off) as *const c_void;
        at_once = crate::weights_at_once(w);
        if at_once.is_none() {
            crate::weights_in_use(w, stream)?;
        }
    }
    note_linear_row_tile_scratch(backend, spec, m);
    if !backend.is_capturing_graph() && epilogue == EpilogueMode::AddBeforeRound && n > 0 {
        let need_beta = bias_bytes_if_f32_beta(spec, act_dtype);
        if need_beta > backend.kernel_workspace_mapped_bytes() {
            backend.kernel_workspace(need_beta)?;
        }
    }
    if let Some(at_once) = at_once {
        return exec_linear_row_tiles(
            backend,
            spec,
            base_u8,
            x,
            m,
            act_dtype,
            input_act,
            rms_w_ptr,
            rms_eps,
            epilogue,
            residual_in_out,
            gate_or_scale,
            seg_ids,
            out,
            scratch,
            at_once,
        );
    }

    if m == 1
        && act_dtype == DType::BF16
        && (k & 7) == 0
        && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
        && matches!(
            &spec.encoding,
            LinearEncoding::Dense {
                dtype: DType::BF16,
                ..
            }
        )
    {
        let res_ptr = if epilogue == EpilogueMode::AddResidual {
            residual_in_out
        } else {
            std::ptr::null_mut()
        };
        return exec_linear_gemv_m1(
            backend,
            spec,
            blob_gpu_base,
            x,
            input_act,
            rms_w_ptr,
            rms_eps,
            res_ptr,
            out,
            scratch,
        );
    }

    match &spec.encoding {
        LinearEncoding::Int8ConvRot {
            group_size,
            w_off,
            scale_off,
            scale_is_scalar,
            bias_f32_off,
            bias_out_off,
        } => {
            quantize_convrot_input(
                x, m, k, *group_size, act_dtype, input_act, rms_w_ptr, rms_eps, scratch, stream,
            )?;

            let w_i8_ptr = base_u8.add(*w_off) as *const c_void;
            let w_sc_ptr = base_u8.add(*scale_off) as *const f32;

            // Fast path: CUTLASS Fused INT8 Dequant GEMM (zero 703 MiB int32 DRAM write/read)
            if !*scale_is_scalar && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                let out_code = act_dtype.gemm_code();
                let bias_out_ptr = bias_out_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                // The kernel's own scratch: the model's when it is large enough, else the
                // backend's kernel workspace, so the kernel never allocates for itself.
                let ws_bytes = cutlass_int8_workspace_bytes(backend, m, n, k, out_code, || {
                    launch_cutlass_int8_dequant(
                        scratch.q_act_i8 as *const c_void,
                        w_i8_ptr,
                        scratch.row_scales as *const c_void,
                        w_sc_ptr as *const c_void,
                        bias_out_ptr,
                        out,
                        m as i64,
                        n as i64,
                        k as i64,
                        out_code,
                        stream,
                    );
                    launch_cutlass_int8_dequant_residual(
                        scratch.q_act_i8 as *const c_void,
                        w_i8_ptr,
                        scratch.row_scales as *const c_void,
                        w_sc_ptr as *const c_void,
                        bias_out_ptr,
                        gate_or_scale as *const c_void,
                        residual_in_out as *const c_void,
                        out,
                        m as i64,
                        n as i64,
                        k as i64,
                        out_code,
                        stream,
                    );
                    launch_cutlass_int8_dequant_residual(
                        scratch.q_act_i8 as *const c_void,
                        w_i8_ptr,
                        scratch.row_scales as *const c_void,
                        w_sc_ptr as *const c_void,
                        bias_out_ptr,
                        std::ptr::null(),
                        residual_in_out as *const c_void,
                        out,
                        m as i64,
                        n as i64,
                        k as i64,
                        out_code,
                        stream,
                    );
                });
                let own = (ws_bytes > (32 << 20))
                    .then(|| backend.kernel_workspace(ws_bytes).ok())
                    .flatten();
                match own {
                    Some((ptr, cap)) => dk_set_cutlass_workspace(ptr, cap),
                    None => dk_set_cutlass_workspace(scratch.c_i32 as *mut c_void, 32 << 20),
                }

                match epilogue {
                    EpilogueMode::None => {
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            out,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            return Ok(());
                        }
                    }
                    EpilogueMode::SegmentedGate if act_dtype == DType::BF16 => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(
                                    out,
                                    residual_in_out,
                                    m * n * 2,
                                    stream,
                                )?;
                            }
                            dk_gated_residual_segmented_bf16(
                                out,
                                epi_tmp,
                                gate_or_scale,
                                seg_ids,
                                m as i64,
                                n as i64,
                                stream,
                            );
                            return Ok(());
                        }
                    }
                    EpilogueMode::ChannelScale if act_dtype == DType::F16 => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(
                                    out,
                                    residual_in_out,
                                    m * n * 2,
                                    stream,
                                )?;
                            }
                            dk_scaled_residual_f16(
                                out,
                                epi_tmp,
                                gate_or_scale,
                                m as i64,
                                n as i64,
                                stream,
                            );
                            return Ok(());
                        }
                    }
                    EpilogueMode::AddBeforeRound => {
                        if launch_cutlass_int8_dequant_residual(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            std::ptr::null(),
                            residual_in_out as *const c_void,
                            out,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            return Ok(());
                        }
                    }
                    EpilogueMode::UniformGateBf16 if act_dtype == DType::BF16 => {
                        if launch_cutlass_int8_dequant_residual(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            gate_or_scale as *const c_void,
                            residual_in_out as *const c_void,
                            out,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            return Ok(());
                        }
                    }
                    EpilogueMode::AddResidual => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(
                                    out,
                                    residual_in_out,
                                    m * n * 2,
                                    stream,
                                )?;
                            }
                            match act_dtype {
                                DType::BF16 => dinkster_kernels::dk_add_inplace_bf16(
                                    out,
                                    epi_tmp,
                                    (m * n) as i64,
                                    stream,
                                ),
                                DType::F16 => dinkster_kernels::dk_add_inplace_f16(
                                    out,
                                    epi_tmp,
                                    (m * n) as i64,
                                    stream,
                                ),
                                _ => unreachable!(),
                            }
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }

            backend.gemm_s8_s32_raw(
                scratch.q_act_i8,
                w_i8_ptr as *const i8,
                scratch.c_i32,
                m,
                n,
                k,
            )?;

            let bias_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());

            match act_dtype {
                DType::BF16 => {
                    dk_int8_dequant_epilogue_bf16(
                        scratch.c_i32,
                        scratch.row_scales,
                        w_sc_ptr,
                        i32::from(*scale_is_scalar),
                        bias_ptr,
                        residual_in_out as *const c_void,
                        gate_or_scale,
                        seg_ids,
                        out,
                        m as i64,
                        n as i64,
                        epilogue as i32,
                        stream,
                    );
                }
                DType::F16 => {
                    dk_int8_dequant_epilogue_f16(
                        scratch.c_i32,
                        scratch.row_scales,
                        w_sc_ptr,
                        i32::from(*scale_is_scalar),
                        bias_ptr,
                        residual_in_out as *const c_void,
                        gate_or_scale,
                        seg_ids,
                        out,
                        m as i64,
                        n as i64,
                        epilogue as i32,
                        stream,
                    );
                }
                _ => unreachable!(),
            }
            Ok(())
        }
        LinearEncoding::Dense {
            dtype,
            w_off,
            bias_off,
        } => {
            let w_ptr = base_u8.add(*w_off) as *const c_void;
            let b_ptr = bias_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Mixed-precision per-layer `FP32` compute inside a 16-bit (`BF16`/`FP16`) activation stream
            // (ComfyUI `manual_cast` mixed-precision semantics: upcast input -> IEEE `FP32` GEMM + `FP32` bias -> downcast output):
            if *dtype == DType::F32 && act_dtype != DType::F32 {
                let (x_act, act_used) = eval_dense_input_act_into(
                    x,
                    m,
                    k,
                    act_dtype,
                    input_act,
                    rms_w_ptr,
                    rms_eps,
                    scratch.act_buf,
                    stream,
                )?;
                let x_f32_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut f32;
                match act_dtype {
                    DType::BF16 => dinkster_kernels::dk_cast_bf16_to_f32(
                        x_act,
                        x_f32_buf,
                        (m * k) as i64,
                        stream,
                    ),
                    DType::F16 => dinkster_kernels::dk_cast_f16_to_f32(
                        x_act,
                        x_f32_buf,
                        (m * k) as i64,
                        stream,
                    ),
                    _ => bail!("Unsupported activation dtype {act_dtype:?} for mixed FP32 linear"),
                }
                let y_f32_buf = scratch.c_i32 as *mut c_void;
                // Adding before rounding: the residual joins the FP32 result through beta = 1.
                let beta = if epilogue == EpilogueMode::AddBeforeRound {
                    match act_dtype {
                        DType::BF16 => dinkster_kernels::dk_cast_bf16_to_f32(
                            residual_in_out as *const c_void,
                            y_f32_buf as *mut f32,
                            (m * n) as i64,
                            stream,
                        ),
                        DType::F16 => dinkster_kernels::dk_cast_f16_to_f32(
                            residual_in_out as *const c_void,
                            y_f32_buf as *mut f32,
                            (m * n) as i64,
                            stream,
                        ),
                        _ => unreachable!(),
                    }
                    1.0
                } else {
                    0.0
                };
                gemm_float_beta(
                    backend,
                    x_f32_buf as *const c_void,
                    w_ptr,
                    b_ptr,
                    y_f32_buf,
                    m,
                    n,
                    k,
                    DType::F32,
                    beta,
                    None,
                )?;
                let (epi_dst, post) = match epilogue {
                    EpilogueMode::None | EpilogueMode::AddBeforeRound => (out, EpilogueMode::None),
                    other => (scratch.act_buf, other),
                };
                match act_dtype {
                    DType::BF16 => dinkster_kernels::dk_cast_f32_to_bf16(
                        y_f32_buf as *const f32,
                        epi_dst,
                        (m * n) as i64,
                        stream,
                    ),
                    DType::F16 => dinkster_kernels::dk_cast_f32_to_f16(
                        y_f32_buf as *const f32,
                        epi_dst,
                        (m * n) as i64,
                        stream,
                    ),
                    _ => unreachable!(),
                }
                return apply_post_gemm_epilogue(
                    epi_dst as *const c_void,
                    m,
                    n,
                    act_dtype,
                    post,
                    residual_in_out,
                    gate_or_scale,
                    seg_ids,
                    out,
                    stream,
                );
            }

            let x_eff = match input_act {
                InputAct::None => x,
                InputAct::SwiGlu => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_swiglu_bf16(
                            x,
                            scratch.act_buf,
                            m as i64,
                            k as i64,
                            stream,
                        ),
                        DType::F16 => dinkster_kernels::dk_swiglu_f16(
                            x,
                            scratch.act_buf,
                            m as i64,
                            k as i64,
                            stream,
                        ),
                        _ => bail!("SwiGLU dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
                InputAct::GeluTanh => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_gelu_tanh_bf16(
                            x,
                            scratch.act_buf,
                            (m * k) as i64,
                            stream,
                        ),
                        DType::F16 => dinkster_kernels::dk_gelu_tanh_f16(
                            x,
                            scratch.act_buf,
                            (m * k) as i64,
                            stream,
                        ),
                        _ => bail!("GeluTanh dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
                InputAct::RmsNorm => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_rms_norm_bf16(
                            x,
                            rms_w_ptr,
                            scratch.act_buf,
                            m as i64,
                            k as i64,
                            rms_eps,
                            0,
                            stream,
                        ),
                        DType::F16 => dinkster_kernels::dk_rms_norm_f16(
                            x,
                            rms_w_ptr,
                            scratch.act_buf,
                            m as i64,
                            k as i64,
                            rms_eps,
                            0,
                            stream,
                        ),
                        _ => bail!("RMSNorm dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
            };

            let epi_tmp = if input_act == InputAct::None {
                scratch.act_buf
            } else {
                let off = (m * k * dtype.byte_size() + 255) & !255;
                (scratch.act_buf as *mut u8).add(off) as *mut c_void
            };

            match epilogue {
                EpilogueMode::None => gemm_round_once(
                    backend, x_eff, w_ptr, b_ptr, out, m, n, k, *dtype, 0.0, None,
                ),
                EpilogueMode::AddBeforeRound => {
                    let (dst, beta, _) = gemm_target(
                        epilogue,
                        residual_in_out,
                        out,
                        epi_tmp,
                        m * n * dtype.byte_size(),
                        stream,
                    )?;
                    gemm_round_once(
                        backend, x_eff, w_ptr, b_ptr, dst, m, n, k, *dtype, beta, None,
                    )
                }
                EpilogueMode::AddResidual => {
                    if out == residual_in_out && b_ptr.is_null() {
                        gemm_round_once(
                            backend,
                            x_eff,
                            w_ptr,
                            std::ptr::null(),
                            out,
                            m,
                            n,
                            k,
                            *dtype,
                            1.0,
                            None,
                        )
                    } else {
                        gemm_round_once(
                            backend, x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 0.0, None,
                        )?;
                        if out != residual_in_out {
                            dinkster_hal::d2d_copy_async(
                                out,
                                residual_in_out,
                                m * n * dtype.byte_size(),
                                stream,
                            )?;
                        }
                        match *dtype {
                            DType::BF16 => dinkster_kernels::dk_add_inplace_bf16(
                                out,
                                epi_tmp,
                                (m * n) as i64,
                                stream,
                            ),
                            DType::F16 => dinkster_kernels::dk_add_inplace_f16(
                                out,
                                epi_tmp,
                                (m * n) as i64,
                                stream,
                            ),
                            DType::F32 => dinkster_kernels::dk_add_inplace_f32(
                                out as *mut f32,
                                epi_tmp as *const f32,
                                (m * n) as i64,
                                stream,
                            ),
                            _ => unreachable!(),
                        }
                        Ok(())
                    }
                }
                EpilogueMode::SegmentedGate => {
                    gemm_round_once(
                        backend, x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 0.0, None,
                    )?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(
                            out,
                            residual_in_out,
                            m * n * dtype.byte_size(),
                            stream,
                        )?;
                    }
                    dk_gated_residual_segmented_bf16(
                        out,
                        epi_tmp,
                        gate_or_scale,
                        seg_ids,
                        m as i64,
                        n as i64,
                        stream,
                    );
                    Ok(())
                }
                EpilogueMode::UniformGateBf16 => {
                    gemm_round_once(
                        backend, x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 0.0, None,
                    )?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(
                            out,
                            residual_in_out,
                            m * n * dtype.byte_size(),
                            stream,
                        )?;
                    }
                    dk_uniform_gated_residual_bf16(
                        out,
                        epi_tmp,
                        gate_or_scale as *const c_void,
                        m as i64,
                        n as i64,
                        stream,
                    );
                    Ok(())
                }
                EpilogueMode::ChannelScale => {
                    gemm_round_once(
                        backend, x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 0.0, None,
                    )?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(
                            out,
                            residual_in_out,
                            m * n * dtype.byte_size(),
                            stream,
                        )?;
                    }
                    dk_scaled_residual_f16(out, epi_tmp, gate_or_scale, m as i64, n as i64, stream);
                    Ok(())
                }
            }
        }
        LinearEncoding::Fp8E4M3 {
            w_off,
            w_scale_f32_off,
            w_scale_is_scalar,
            input_scale_f32_off,
            bias_out_off,
            full_precision_mm,
            svd,
            ..
        } => {
            let w_ptr = base_u8.add(*w_off);
            let w_sc_ptr = base_u8.add(*w_scale_f32_off) as *const f32;
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            if svd.is_none()
                && !*full_precision_mm
                && *w_scale_is_scalar
                && act_dtype == DType::BF16
                && dinkster_hal::DeviceBackend::capabilities(backend).supports_fp8_matrix
            {
                let ck_act = match input_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                let d_in_sc = input_scale_f32_off
                    .map(|o| base_u8.add(o) as *const f32)
                    .unwrap_or(std::ptr::null());
                dk_fp8_quant_act(
                    x,
                    act_dtype.gemm_code(),
                    ck_act,
                    rms_w_ptr,
                    rms_eps,
                    d_in_sc,
                    scratch.act_buf,
                    scratch.q_act_i8 as *mut u8,
                    scratch.row_scales,
                    m as i64,
                    k as i64,
                    stream,
                );
                let d_scale_a = if !d_in_sc.is_null() {
                    d_in_sc
                } else {
                    scratch.row_scales as *const f32
                };
                let (gemm_dst, beta, post) = gemm_target(
                    epilogue,
                    residual_in_out,
                    out,
                    scratch.act_buf,
                    m * n * act_dtype.byte_size(),
                    stream,
                )?;
                if backend
                    .gemm_fp8_bf16_raw(
                        scratch.q_act_i8 as *const c_void,
                        w_ptr as *const c_void,
                        d_scale_a,
                        w_sc_ptr,
                        b_out_ptr,
                        gemm_dst,
                        m,
                        n,
                        k,
                        1.0,
                        beta,
                    )
                    .is_ok()
                {
                    return apply_post_gemm_epilogue(
                        gemm_dst as *const c_void,
                        m,
                        n,
                        act_dtype,
                        post,
                        residual_in_out,
                        gate_or_scale,
                        seg_ids,
                        out,
                        stream,
                    );
                }
            }

            // L2-tiled FP8 -> BF16/FP16 dequant + cuBLASLt (+ optional SVD residual)
            let (x_for_svd, mut act_used) = eval_dense_input_act_into(
                x,
                m,
                k,
                act_dtype,
                input_act,
                rms_w_ptr,
                rms_eps,
                scratch.act_buf,
                stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let x_eff = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };
            let (epi_dst, beta, post) = gemm_target(
                epilogue,
                residual_in_out,
                out,
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                m * n * act_dtype.byte_size(),
                stream,
            )?;
            let tile_n = dequant_columns(m, k, n)?;
            if tile_n == n {
                dk_fp8_dequant_tile(
                    w_ptr,
                    w_sc_ptr,
                    i32::from(*w_scale_is_scalar),
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                );
                gemm_round_once(
                    backend,
                    x_eff,
                    scratch.c_i32 as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m,
                    n,
                    k,
                    act_dtype,
                    beta,
                    None,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    dk_fp8_dequant_tile(
                        w_ptr,
                        w_sc_ptr,
                        i32::from(*w_scale_is_scalar),
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    );
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    if beta != 0.0 {
                        load_column_tile(epi_dst, m, n, r0, rn, tile_out_buf, stream);
                    }
                    gemm_round_once(
                        backend,
                        x_eff,
                        tile_w_buf as *const c_void,
                        b_tile,
                        tile_out_buf,
                        m,
                        rn,
                        k,
                        act_dtype,
                        beta,
                        None,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }
            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend,
                    sv,
                    base_u8,
                    x_for_svd,
                    m,
                    n,
                    k,
                    act_dtype,
                    scratch.c_i32 as *mut c_void,
                    epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void,
                m,
                n,
                act_dtype,
                post,
                residual_in_out,
                gate_or_scale,
                seg_ids,
                out,
                stream,
            )
        }
        LinearEncoding::MxFp8 {
            w_e4m3_off,
            scale_e8m0_off,
            swizzled_scale_off,
            bias_out_off,
            svd,
            ..
        } => {
            // A share follows the unsplit call, which has more rows than one.
            if m == 1
                && rows.unsplit == 1
                && act_dtype == DType::BF16
                && svd.is_none()
                && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
            {
                let res_ptr = if epilogue == EpilogueMode::AddResidual {
                    residual_in_out
                } else {
                    std::ptr::null_mut()
                };
                return exec_linear_gemv_m1(
                    backend,
                    spec,
                    blob_gpu_base,
                    x,
                    input_act,
                    rms_w_ptr,
                    rms_eps,
                    res_ptr,
                    out,
                    scratch,
                );
            }
            let w_ptr = base_u8.add(*w_e4m3_off);
            let sc_ptr = base_u8.add(*scale_e8m0_off);
            let swiz_sc_ptr = base_u8.add(*swizzled_scale_off);
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let elem_sz = act_dtype.byte_size();
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Ultra-fast path on Blackwell (`sm_120+`) when no SVD residual is attached:
            // fuse `None` / `GeluTanh` directly into vectorized `dk_mxfp8_quantize_act_swizzled`
            // (eliminating the full `[M, K]` BF16 DRAM round-trip on `ffn.2`) and run hardware `VEC32_UE8M0` GEMM!
            let native = match mxfp8_rows(rows, k, n) {
                Mxfp8Rows::Native { aligned, last } if act_dtype == DType::BF16 => Some((aligned, last)),
                _ => None,
            };
            if let (Some((aligned, last)), true) = (
                native,
                svd.is_none()
                    && smooth_ptr.is_null()
                    && matches!(input_act, InputAct::None | InputAct::GeluTanh),
            ) {
                let fused_act = if input_act == InputAct::GeluTanh {
                    1
                } else {
                    0
                };
                let (epi_dst, beta, post) = gemm_target(
                    epilogue,
                    residual_in_out,
                    out,
                    scratch.act_buf,
                    m * n * act_dtype.byte_size(),
                    stream,
                )?;
                if mxfp8_native_product(
                    backend,
                    x,
                    fused_act,
                    aligned,
                    last,
                    n,
                    k,
                    w_ptr as *const c_void,
                    swiz_sc_ptr as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    beta,
                    scratch,
                    stream,
                )? {
                    note_mxfp8_dispatch("native", rows, n, k);
                    return apply_post_gemm_epilogue(
                        epi_dst as *const c_void,
                        m,
                        n,
                        act_dtype,
                        post,
                        residual_in_out,
                        gate_or_scale,
                        seg_ids,
                        out,
                        stream,
                    );
                }
            }

            let (x_for_svd, mut act_used) = eval_dense_input_act_into(
                x,
                m,
                k,
                act_dtype,
                input_act,
                rms_w_ptr,
                rms_eps,
                scratch.act_buf,
                stream,
            )?;
            let x_eff = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };
            let (epi_dst, beta, post) = gemm_target(
                epilogue,
                residual_in_out,
                out,
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                m * n * act_dtype.byte_size(),
                stream,
            )?;

            // Fast path on Blackwell (`sm_120+`) for pre-evaluated input activations (`SwiGlu` / `RmsNorm` / `SVD`):
            let mut ran_hw_mxfp8 = false;
            if let Some((aligned, last)) = native {
                ran_hw_mxfp8 = mxfp8_native_product(
                    backend,
                    x_eff,
                    0,
                    aligned,
                    last,
                    n,
                    k,
                    w_ptr as *const c_void,
                    swiz_sc_ptr as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    beta,
                    scratch,
                    stream,
                )?;
            }

            note_mxfp8_dispatch(if ran_hw_mxfp8 { "native" } else { "decoded" }, rows, n, k);
            if !ran_hw_mxfp8 {
                let tile_n = dequant_columns(m, k, n)?;
                if tile_n == n {
                    dk_mxfp8_dequant_tile(
                        w_ptr,
                        sc_ptr,
                        scratch.c_i32 as *mut c_void,
                        act_dtype.gemm_code(),
                        0,
                        n as i64,
                        k as i64,
                        stream,
                    );
                    gemm_round_once(
                        backend,
                        x_eff,
                        scratch.c_i32 as *const c_void,
                        b_out_ptr,
                        epi_dst,
                        m,
                        n,
                        k,
                        act_dtype,
                        beta,
                        None,
                    )?;
                } else {
                    let tile_w_buf = scratch.c_i32 as *mut c_void;
                    let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                    let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                    let mut r0 = 0usize;
                    while r0 < n {
                        let rn = (n - r0).min(tile_n);
                        dk_mxfp8_dequant_tile(
                            w_ptr,
                            sc_ptr,
                            tile_w_buf,
                            act_dtype.gemm_code(),
                            r0 as i64,
                            rn as i64,
                            k as i64,
                            stream,
                        );
                        let b_tile = if b_out_ptr.is_null() {
                            std::ptr::null()
                        } else {
                            (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                        };
                        if beta != 0.0 {
                            load_column_tile(epi_dst, m, n, r0, rn, tile_out_buf, stream);
                        }
                        gemm_round_once(
                            backend,
                            x_eff,
                            tile_w_buf as *const c_void,
                            b_tile,
                            tile_out_buf,
                            m,
                            rn,
                            k,
                            act_dtype,
                            beta,
                            None,
                        )?;
                        dk_copy_2d_strided_bf16(
                            tile_out_buf as *const c_void,
                            (m * rn) as i64,
                            rn as i64,
                            (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                            (m * n) as i64,
                            n as i64,
                            1,
                            m as i32,
                            rn as i32,
                            stream,
                        );
                        r0 += rn;
                    }
                }
            }
            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend,
                    sv,
                    base_u8,
                    x_for_svd,
                    m,
                    n,
                    k,
                    act_dtype,
                    scratch.c_i32 as *mut c_void,
                    epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void,
                m,
                n,
                act_dtype,
                post,
                residual_in_out,
                gate_or_scale,
                seg_ids,
                out,
                stream,
            )
        }
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_out_off,
            ..
        } => {
            if m == 1
                && act_dtype == DType::BF16
                && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
            {
                let res_ptr = if epilogue == EpilogueMode::AddResidual {
                    residual_in_out
                } else {
                    std::ptr::null_mut()
                };
                return exec_linear_gemv_m1(
                    backend,
                    spec,
                    blob_gpu_base,
                    x,
                    input_act,
                    rms_w_ptr,
                    rms_eps,
                    res_ptr,
                    out,
                    scratch,
                );
            }
            let w_ptr = base_u8.add(*w_blocks_off);
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let (x_eff, act_used) = eval_dense_input_act_into(
                x,
                m,
                k,
                act_dtype,
                input_act,
                rms_w_ptr,
                rms_eps,
                scratch.act_buf,
                stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let (epi_dst, beta, post) = gemm_target(
                epilogue,
                residual_in_out,
                out,
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                m * n * act_dtype.byte_size(),
                stream,
            )?;
            let tile_n = dequant_columns(m, k, n)?;
            if tile_n == n {
                if !dk_gguf_dequant_tile(
                    w_ptr,
                    *ggml_type,
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                ) {
                    bail!("dk_gguf_dequant_tile failed for ggml_type={ggml_type}, N={n}, K={k}");
                }
                gemm_round_once(
                    backend,
                    x_eff,
                    scratch.c_i32 as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m,
                    n,
                    k,
                    act_dtype,
                    beta,
                    None,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    if !dk_gguf_dequant_tile(
                        w_ptr,
                        *ggml_type,
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    ) {
                        bail!("dk_gguf_dequant_tile failed for ggml_type={ggml_type}, r0={r0}, rn={rn}, K={k}");
                    }
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    if beta != 0.0 {
                        load_column_tile(epi_dst, m, n, r0, rn, tile_out_buf, stream);
                    }
                    gemm_round_once(
                        backend,
                        x_eff,
                        tile_w_buf as *const c_void,
                        b_tile,
                        tile_out_buf,
                        m,
                        rn,
                        k,
                        act_dtype,
                        beta,
                        None,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void,
                m,
                n,
                act_dtype,
                post,
                residual_in_out,
                gate_or_scale,
                seg_ids,
                out,
                stream,
            )
        }
        LinearEncoding::MixedSiblings { parts } => {
            if act_dtype != DType::BF16 && act_dtype != DType::F16 {
                bail!("MixedSiblings requires 16-bit BF16/FP16 activations, got {act_dtype:?}");
            }
            let (x_eff, act_used) = eval_dense_input_act_into(
                x,
                m,
                k,
                act_dtype,
                input_act,
                rms_w_ptr,
                rms_eps,
                scratch.act_buf,
                stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let align = |v: usize| (v + 255) & !255;
            let mut sub_off = act_used;
            let tmp = (scratch.act_buf as *mut u8).add(sub_off) as *mut c_void;
            let (epi_dst, beta, post) =
                gemm_target(epilogue, residual_in_out, out, tmp, m * n * elem_sz, stream)?;
            if epi_dst == tmp {
                sub_off += align(m * n * elem_sz);
            }
            // Adding before rounding: each part adds its slice of the residual itself.
            let part_epilogue = if beta != 0.0 {
                EpilogueMode::AddBeforeRound
            } else {
                EpilogueMode::None
            };
            for part in parts {
                let part_n = part.spec.out_features;
                let part_out = (scratch.act_buf as *mut u8).add(sub_off) as *mut c_void;
                let child_act = (scratch.act_buf as *mut u8)
                    .add(sub_off + align(m * part_n * elem_sz))
                    as *mut c_void;
                let child_scratch = LinearScratch {
                    q_act_i8: scratch.q_act_i8,
                    row_scales: scratch.row_scales,
                    c_i32: scratch.c_i32,
                    act_buf: child_act,
                };
                if beta != 0.0 {
                    load_column_tile(epi_dst, m, n, part.col_offset, part_n, part_out, stream);
                }
                exec_linear(
                    backend,
                    &part.spec,
                    blob_gpu_base,
                    x_eff,
                    rows,
                    act_dtype,
                    InputAct::None,
                    std::ptr::null(),
                    rms_eps,
                    part_epilogue,
                    part_out,
                    std::ptr::null(),
                    std::ptr::null(),
                    part_out,
                    &child_scratch,
                )?;
                dk_copy_2d_strided_bf16(
                    part_out as *const c_void,
                    (m * part_n) as i64,
                    part_n as i64,
                    (epi_dst as *mut u8).add(part.col_offset * elem_sz) as *mut c_void,
                    (m * n) as i64,
                    n as i64,
                    1,
                    m as i32,
                    part_n as i32,
                    stream,
                );
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void,
                m,
                n,
                act_dtype,
                post,
                residual_in_out,
                gate_or_scale,
                seg_ids,
                out,
                stream,
            )
        }
        LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            pre_quant_scale_off,
            bias_f32_off,
            bias_out_off,
            full_precision_mm,
            svd,
        } => {
            let w_fp4_ptr = base_u8.add(*w_fp4_off);
            let sfb_ptr = base_u8.add(*sfb_ue4m3_off);
            let w_s2_ptr = base_u8.add(*w_scale2_f32_off) as *const f32;
            let pqs_ptr = pre_quant_scale_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let b_f32_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Fast path: Native Blackwell sm_120a NVFP4 x NVFP4 Tensor Core GEMM!
            if !*full_precision_mm
                && (k & 63) == 0
                && (act_dtype == DType::BF16 || act_dtype == DType::F16)
            {
                let ck_act = match input_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                let m_pad = (m + 63) & !63;
                let align = |v: usize| (v + 255) & !255;
                let q_bytes = align(m_pad * (k / 2));
                let sfa_bytes = align(m_pad * (k / 16));
                // For m < 256 use c_i32 (>= 32 MiB); for m >= 256 use q_act_i8 (0.57 * m_pad * k < m * k)
                let pack_base = if m < 256 {
                    scratch.c_i32 as *mut u8
                } else {
                    scratch.q_act_i8 as *mut u8
                };
                let q_fp4_act = pack_base;
                let sfa_act = pack_base.add(q_bytes);
                let act_s2 = pack_base.add(q_bytes + sfa_bytes) as *mut f32;

                let x_act_save = if svd.is_some() {
                    scratch.act_buf
                } else {
                    std::ptr::null_mut()
                };

                dk_nvfp4_quant_act(
                    x,
                    act_dtype.gemm_code(),
                    ck_act,
                    rms_w_ptr,
                    rms_eps,
                    pqs_ptr,
                    smooth_ptr,
                    x_act_save,
                    q_fp4_act,
                    sfa_act,
                    act_s2,
                    m as i64,
                    m_pad as i64,
                    k as i64,
                    stream,
                );

                if let Some(sv) = svd {
                    let elem_sz = act_dtype.byte_size();
                    let off = align(m * k * elem_sz);
                    let (epi_dst, beta, post) = gemm_target(
                        epilogue,
                        residual_in_out,
                        out,
                        (scratch.act_buf as *mut u8).add(off) as *mut c_void,
                        m * n * act_dtype.byte_size(),
                        stream,
                    )?;
                    if dk_nvfp4_gemm(
                        q_fp4_act,
                        w_fp4_ptr,
                        sfa_act,
                        sfb_ptr,
                        act_s2,
                        w_s2_ptr,
                        b_f32_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        epi_dst,
                        act_dtype.gemm_code(),
                        m as i64,
                        m_pad as i64,
                        n as i64,
                        k as i64,
                        if beta != 0.0 {
                            EpilogueMode::AddBeforeRound as i32
                        } else {
                            EpilogueMode::None as i32
                        },
                        stream,
                    ) {
                        accumulate_svd_residual_gemm(
                            backend,
                            sv,
                            base_u8,
                            x_act_save as *const c_void,
                            m,
                            n,
                            k,
                            act_dtype,
                            scratch.c_i32 as *mut c_void,
                            epi_dst,
                        )?;
                        return apply_post_gemm_epilogue(
                            epi_dst as *const c_void,
                            m,
                            n,
                            act_dtype,
                            post,
                            residual_in_out,
                            gate_or_scale,
                            seg_ids,
                            out,
                            stream,
                        );
                    }
                } else if dk_nvfp4_gemm(
                    q_fp4_act,
                    w_fp4_ptr,
                    sfa_act,
                    sfb_ptr,
                    act_s2,
                    w_s2_ptr,
                    b_f32_ptr,
                    residual_in_out as *const c_void,
                    gate_or_scale,
                    seg_ids,
                    out,
                    act_dtype.gemm_code(),
                    m as i64,
                    m_pad as i64,
                    n as i64,
                    k as i64,
                    epilogue as i32,
                    stream,
                ) {
                    return Ok(());
                }
            }

            // Weight-only AWQ (`full_precision_mm == true`) or pre-Blackwell L2-tiled dequant + cuBLASLt GEMM!
            let (x_raw_act, mut act_used) = eval_dense_input_act_into(
                x,
                m,
                k,
                act_dtype,
                input_act,
                rms_w_ptr,
                rms_eps,
                scratch.act_buf,
                stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let x_for_svd = if !pqs_ptr.is_null() {
                let pqs_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_raw_act,
                    pqs_ptr,
                    std::ptr::null(),
                    pqs_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                pqs_buf as *const c_void
            } else {
                x_raw_act
            };
            let x_for_main = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };

            let (epi_dst, beta, post) = gemm_target(
                epilogue,
                residual_in_out,
                out,
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                m * n * act_dtype.byte_size(),
                stream,
            )?;

            // Fast W4A16 Tensor-Core MMA (`M <= 64`): reads 4-bit weights ONCE directly from HBM (`0` global BF16 tile writes)
            let ran_w4a16 = if m <= 64 && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                dk_nvfp4_w4a16_mma_gemm(
                    x_for_main,
                    w_fp4_ptr,
                    sfb_ptr,
                    w_s2_ptr,
                    b_f32_ptr,
                    epi_dst,
                    act_dtype.gemm_code(),
                    m as i64,
                    n as i64,
                    k as i64,
                    stream,
                )
            } else {
                false
            };

            let tile_n = dequant_columns(m, k, n)?;
            if ran_w4a16 {
                // Handled directly by fused W4A16 MMA!
            } else if tile_n == n {
                dk_nvfp4_dequant_tile(
                    w_fp4_ptr,
                    sfb_ptr,
                    w_s2_ptr,
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                );
                gemm_round_once(
                    backend,
                    x_for_main,
                    scratch.c_i32 as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m,
                    n,
                    k,
                    act_dtype,
                    beta,
                    None,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    dk_nvfp4_dequant_tile(
                        w_fp4_ptr,
                        sfb_ptr,
                        w_s2_ptr,
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    );
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    if beta != 0.0 {
                        load_column_tile(epi_dst, m, n, r0, rn, tile_out_buf, stream);
                    }
                    gemm_round_once(
                        backend,
                        x_for_main,
                        tile_w_buf as *const c_void,
                        b_tile,
                        tile_out_buf,
                        m,
                        rn,
                        k,
                        act_dtype,
                        beta,
                        None,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }

            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend,
                    sv,
                    base_u8,
                    x_for_svd,
                    m,
                    n,
                    k,
                    act_dtype,
                    scratch.c_i32 as *mut c_void,
                    epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void,
                m,
                n,
                act_dtype,
                post,
                residual_in_out,
                gate_or_scale,
                seg_ids,
                out,
                stream,
            )
        }
        LinearEncoding::TelaW4A8 { group_size, w_q4_off, scales_off, bias_off, svd } => {
            if act_dtype != DType::BF16 || scratch.c_i32.is_null() {
                bail!("Tela W4A8 requires BF16 input and dequantization scratch");
            }
            let (xa, _) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let tile = tela::tile_rows(k, *group_size, svd.rank)?;
            for start in (0..m).step_by(tile) {
                let rows = tile.min(m - start);
                let input = xa.byte_add(start * k * 2);
                let codes = scratch.c_i32.cast::<i8>();
                let mid = codes.add(rows * k).cast::<c_void>();
                backend.gemm_float_raw(
                    input, base_u8.add(svd.down_bf16_off).cast(), std::ptr::null(), mid,
                    rows, svd.rank, k, DType::BF16, 1.0, 0.0,
                )?;
                let args = dinkster_kernels::vtable::TelaW4A8 {
                    x: input,
                    smooth: base_u8.add(svd.smooth_off.unwrap()).cast(),
                    weights: base_u8.add(*w_q4_off),
                    scales: base_u8.add(*scales_off).cast(),
                    mid,
                    up: base_u8.add(svd.up_bf16_off).cast(),
                    bias: bias_off.map_or(std::ptr::null(), |off| base_u8.add(off).cast()),
                    residual: residual_in_out.wrapping_byte_add(start * n * 2),
                    gate: gate_or_scale,
                    segments: if seg_ids.is_null() { seg_ids } else { seg_ids.add(start) },
                    out: out.byte_add(start * n * 2),
                    codes,
                    act_scales: mid.byte_add(rows * svd.rank * 2),
                    m: rows.try_into()?, n: n.try_into()?, k: k.try_into()?,
                    rank: svd.rank.try_into()?, group: *group_size as i32, epilogue: epilogue as i32,
                };
                dinkster_kernels::dk_tela_w4a8(&args, stream)?;
            }
            Ok(())
        }
        LinearEncoding::W4A8ConvRot {
            bits,
            group_size,
            convrot_groupsize,
            w_q4_off,
            s_rel_e4m3_off,
            s_channel_f32_off,
            codebook_f32_off,
            bias_f32_off,
            bias_out_off,
            svd,
        } => {
            let mut act_used = 0usize;
            let elem_sz = act_dtype.byte_size();
            let (x_for_convrot, convrot_act, x_for_svd) = if let Some(sv) = svd {
                let (xa, used) = eval_dense_input_act_into(
                    x,
                    m,
                    k,
                    act_dtype,
                    input_act,
                    rms_w_ptr,
                    rms_eps,
                    scratch.act_buf,
                    stream,
                )?;
                act_used = used;
                if let Some(sm_off) = sv.smooth_off {
                    let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                    act_used += (m * k * elem_sz + 255) & !255;
                    dk_apply_prequant_or_smooth(
                        xa,
                        std::ptr::null(),
                        base_u8.add(sm_off) as *const c_void,
                        sm_buf,
                        act_dtype.gemm_code(),
                        m as i64,
                        k as i64,
                        stream,
                    );
                    (sm_buf as *const c_void, InputAct::None, xa)
                } else {
                    (xa, InputAct::None, xa)
                }
            } else {
                (x, input_act, std::ptr::null())
            };

            if *convrot_groupsize == 256
                && k % 256 == 0
                && k <= 16384
                && (act_dtype == DType::BF16 || act_dtype == DType::F16)
            {
                let ck_act = match convrot_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                launch_quantize_int8_rowwise_convrot64_kernel(
                    x_for_convrot,
                    scratch.q_act_i8 as *mut c_void,
                    scratch.row_scales as *mut c_void,
                    m as i64,
                    k as i64,
                    256,
                    act_dtype.gemm_code(),
                    false,
                    ck_act,
                    0,
                    rms_w_ptr,
                    rms_eps,
                    stream,
                );
            } else {
                match act_dtype {
                    DType::BF16 => dk_hadamard_quant_int8_bf16(
                        x_for_convrot,
                        rms_w_ptr,
                        scratch.q_act_i8,
                        scratch.row_scales,
                        m as i64,
                        k as i64,
                        *convrot_groupsize as i32,
                        convrot_act as i32,
                        rms_eps,
                        stream,
                    ),
                    DType::F16 => dk_hadamard_quant_int8_f16(
                        x_for_convrot,
                        rms_w_ptr,
                        scratch.q_act_i8,
                        scratch.row_scales,
                        m as i64,
                        k as i64,
                        *convrot_groupsize as i32,
                        convrot_act as i32,
                        rms_eps,
                        stream,
                    ),
                    other => bail!("W4A8ConvRot unsupported activation dtype {other:?}"),
                }
            }

            let w_q4_ptr = base_u8.add(*w_q4_off);
            let s_rel_ptr = base_u8.add(*s_rel_e4m3_off);
            let s_chan_ptr = base_u8.add(*s_channel_f32_off) as *const f32;
            let cb_ptr = codebook_f32_off.map_or(std::ptr::null(), |off| base_u8.add(off).cast::<f32>());
            let b_f32_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Multi-plane rows must never reach the nibble unpacker or its full-matrix scratch.
            if *bits != 4 || ((m <= 128 || n * k > (24 << 20)) && *group_size == 16 && (k & 31) == 0) {
                let run_mma = |residual, gate, segments, dst, mode| -> Result<bool> {
                    if *bits == 4 {
                        return Ok(dk_w4a8_mma_gemm(
                            scratch.q_act_i8, scratch.row_scales, w_q4_ptr, s_rel_ptr, s_chan_ptr,
                            cb_ptr, b_f32_ptr, residual, gate, segments, dst, act_dtype.gemm_code(),
                            m as i64, n as i64, k as i64, *group_size as i32, mode, stream,
                        ));
                    }
                    dinkster_kernels::dk_grouped_int8_mma(
                        scratch.q_act_i8, scratch.row_scales, w_q4_ptr, s_rel_ptr, s_chan_ptr,
                        cb_ptr, b_f32_ptr, residual, gate, segments, dst, act_dtype.gemm_code(),
                        m as i64, n as i64, k as i64, *group_size as i32, *bits as i32, mode,
                        scratch.c_i32.cast(), if svd.is_none() { workspace.available_bytes } else { 0 }, stream,
                    )?;
                    Ok(true)
                };
                if let Some(sv) = svd {
                    let (epi_dst, beta, post) = gemm_target(
                        epilogue,
                        residual_in_out,
                        out,
                        (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                        m * n * act_dtype.byte_size(),
                        stream,
                    )?;
                    if run_mma(
                        if beta != 0.0 { epi_dst.cast_const() } else { std::ptr::null() },
                        std::ptr::null(),
                        std::ptr::null(),
                        epi_dst,
                        if beta != 0.0 {
                            EpilogueMode::AddBeforeRound as i32
                        } else {
                            EpilogueMode::None as i32
                        },
                    )? {
                        accumulate_svd_residual_gemm(
                            backend,
                            sv,
                            base_u8,
                            x_for_svd,
                            m,
                            n,
                            k,
                            act_dtype,
                            scratch.c_i32 as *mut c_void,
                            epi_dst,
                        )?;
                        return apply_post_gemm_epilogue(
                            epi_dst as *const c_void,
                            m,
                            n,
                            act_dtype,
                            post,
                            residual_in_out,
                            gate_or_scale,
                            seg_ids,
                            out,
                            stream,
                        );
                    }
                } else if run_mma(
                    residual_in_out as *const c_void,
                    gate_or_scale,
                    seg_ids,
                    out,
                    epilogue as i32,
                )? {
                    return Ok(());
                }
            }

            // Fast path 2 (M > 128, N*K <= 24 MiB): unpack W4 -> L2-resident INT8 + CUTLASS INT8 Tensor Core GEMM!
            let unpack_i8_ptr = scratch.c_i32 as *mut i8;
            let cutlass_ws_ptr =
                (scratch.c_i32 as *mut u8).add((n * k + 255) & !255) as *mut c_void;
            dk_w4a8_unpack_i8_tile(
                w_q4_ptr,
                s_rel_ptr,
                cb_ptr,
                unpack_i8_ptr,
                0,
                n as i64,
                k as i64,
                *group_size as i32,
                stream,
            );
            dk_set_cutlass_workspace(cutlass_ws_ptr, 8 << 20);
            let (epi_dst, beta, post) = gemm_target(
                epilogue,
                residual_in_out,
                out,
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void,
                m * n * act_dtype.byte_size(),
                stream,
            )?;
            let ran = if beta != 0.0 {
                launch_cutlass_int8_dequant_residual(
                    scratch.q_act_i8 as *const c_void,
                    unpack_i8_ptr as *const c_void,
                    scratch.row_scales as *const c_void,
                    s_chan_ptr as *const c_void,
                    b_out_ptr,
                    std::ptr::null(),
                    epi_dst,
                    epi_dst,
                    m as i64,
                    n as i64,
                    k as i64,
                    act_dtype.gemm_code(),
                    stream,
                )
            } else {
                launch_cutlass_int8_dequant(
                    scratch.q_act_i8 as *const c_void,
                    unpack_i8_ptr as *const c_void,
                    scratch.row_scales as *const c_void,
                    s_chan_ptr as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m as i64,
                    n as i64,
                    k as i64,
                    act_dtype.gemm_code(),
                    stream,
                )
            };
            if ran {
                if let Some(sv) = svd {
                    accumulate_svd_residual_gemm(
                        backend,
                        sv,
                        base_u8,
                        x_for_svd,
                        m,
                        n,
                        k,
                        act_dtype,
                        cutlass_ws_ptr,
                        epi_dst,
                    )?;
                }
                return apply_post_gemm_epilogue(
                    epi_dst as *const c_void,
                    m,
                    n,
                    act_dtype,
                    post,
                    residual_in_out,
                    gate_or_scale,
                    seg_ids,
                    out,
                    stream,
                );
            }

            bail!("W4A8ConvRot execution failed for M={m}, N={n}, K={k}, group_size={group_size}")
        }
    }
}

/// Bandwidth-optimal fused `M = 1` GEMV dispatcher for autoregressive LLM token decode (`CUgraph`-capturable).
/// Fuses `InputAct::{None, SwiGlu, RmsNorm, GeluTanh}` + `BF16` (`dk_bf16_gemv_fused`) or `INT8 ConvRot`
/// (`dk_int8_gemv_convrot_fused`) + optional `AddResidual` into ONE single kernel launch!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_gemv_m1(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x_bf16: *const c_void,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    residual_bf16: *mut c_void, // pass non-null for `out = residual + linear(x)`
    out_bf16: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    let stream = backend.compute_stream();
    // Models call this directly as well as through `exec_linear`.
    if let Some(w_off) = spec.weight_offset() {
        crate::weights_in_use(
            (blob_gpu_base as *const u8).add(w_off) as *const c_void,
            stream,
        )?;
    }
    let n = spec.out_features;
    let k = spec.in_features;
    let base_u8 = blob_gpu_base as *const u8;

    match &spec.encoding {
        LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_bf16_gemv_fused(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off) as *const c_void,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::Int8ConvRot {
            group_size,
            w_off,
            scale_off,
            scale_is_scalar,
            bias_out_off,
            ..
        } if *group_size == 256 && k % 256 == 0 => {
            let ck_act = match input_act {
                InputAct::None => 0,
                InputAct::GeluTanh => 1,
                InputAct::SwiGlu => 2,
                InputAct::RmsNorm => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let scale_cnt = if *scale_is_scalar { 1i64 } else { n as i64 };
            if dk_int8_gemv_convrot_fused(
                x_bf16,
                DType::BF16.gemm_code(),
                ck_act,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off) as *const c_void,
                base_u8.add(*scale_off) as *const c_void,
                b_ptr,
                bias_out_off.is_some(),
                out_bf16,
                DType::BF16.gemm_code(),
                n as i64,
                k as i64,
                scale_cnt,
                residual_bf16 as *const c_void,
                stream,
            ) {
                return Ok(());
            }
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend,
                spec,
                blob_gpu_base,
                x_bf16,
                1,
                DType::BF16,
                input_act,
                rms_w_ptr,
                rms_eps,
                epi,
                residual_bf16,
                std::ptr::null(),
                std::ptr::null(),
                out_bf16,
                scratch,
            )
        }
        LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            pre_quant_scale_off,
            bias_out_off,
            svd,
            ..
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let pqs_ptr = pre_quant_scale_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let x_act_save = if svd.is_some() {
                scratch.act_buf
            } else {
                std::ptr::null_mut()
            };
            dk_nvfp4_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                pqs_ptr,
                smooth_ptr,
                x_act_save,
                base_u8.add(*w_fp4_off),
                base_u8.add(*sfb_ue4m3_off),
                base_u8.add(*w_scale2_f32_off) as *const f32,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            if let Some(sv) = svd {
                dk_svd_residual_m1_bf16(
                    x_act_save as *const c_void,
                    base_u8.add(sv.down_bf16_off) as *const c_void,
                    base_u8.add(sv.up_bf16_off) as *const c_void,
                    scratch.row_scales,
                    out_bf16,
                    n as i32,
                    k as i32,
                    sv.rank as i32,
                    stream,
                );
            }
            Ok(())
        }
        LinearEncoding::Fp8E4M3 {
            w_off,
            w_scale_f32_off,
            w_scale_is_scalar,
            bias_out_off,
            svd: None,
            ..
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_fp8_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off),
                base_u8.add(*w_scale_f32_off) as *const f32,
                i32::from(*w_scale_is_scalar),
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::MxFp8 {
            w_e4m3_off,
            scale_e8m0_off,
            bias_out_off,
            svd: None,
            ..
        } if k * 2 <= 96 * 1024 => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_mxfp8_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_e4m3_off),
                base_u8.add(*scale_e8m0_off),
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_out_off,
            ..
        } if k * 2 <= 96 * 1024 => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            if dk_gguf_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_blocks_off),
                *ggml_type,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            ) {
                return Ok(());
            }
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend,
                spec,
                blob_gpu_base,
                x_bf16,
                1,
                DType::BF16,
                input_act,
                rms_w_ptr,
                rms_eps,
                epi,
                residual_bf16,
                std::ptr::null(),
                std::ptr::null(),
                out_bf16,
                scratch,
            )
        }
        LinearEncoding::W4A8ConvRot {
            bits: 4,
            group_size,
            convrot_groupsize,
            w_q4_off,
            s_rel_e4m3_off,
            s_channel_f32_off,
            codebook_f32_off: Some(codebook_f32_off),
            bias_out_off,
            svd,
            ..
        } if *convrot_groupsize == 256 && k % 256 == 0 && svd.is_none() => {
            let ck_act = match input_act {
                InputAct::None => 0,
                InputAct::GeluTanh => 1,
                InputAct::SwiGlu => 2,
                InputAct::RmsNorm => 3,
            };
            launch_quantize_int8_rowwise_convrot64_kernel(
                x_bf16,
                scratch.q_act_i8 as *mut c_void,
                scratch.row_scales as *mut c_void,
                1,
                k as i64,
                256,
                DType::BF16.gemm_code(),
                false,
                ck_act,
                0,
                rms_w_ptr,
                rms_eps,
                stream,
            );
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_w4a8_gemv_i8act_bf16(
                scratch.q_act_i8,
                scratch.row_scales,
                base_u8.add(*w_q4_off),
                base_u8.add(*s_rel_e4m3_off),
                base_u8.add(*s_channel_f32_off) as *const f32,
                base_u8.add(*codebook_f32_off) as *const f32,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                *group_size as i32,
                stream,
            );
            Ok(())
        }
        _ => {
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend,
                spec,
                blob_gpu_base,
                x_bf16,
                1,
                DType::BF16,
                input_act,
                rms_w_ptr,
                rms_eps,
                epi,
                residual_bf16,
                std::ptr::null(),
                std::ptr::null(),
                out_bf16,
                scratch,
            )
        }
    }
}

/// Whether `exec_linear_gemv_m1_f32` runs this layer for a decode step without rounding
/// anything between its input and its output: BF16 or GGUF weights, read as they are stored.
pub fn linear_decodes_over_f32_activations(spec: &LinearSpec) -> bool {
    match &spec.encoding {
        LinearEncoding::Dense { dtype, .. } => *dtype == DType::BF16,
        LinearEncoding::Gguf { .. } => true,
        LinearEncoding::MixedSiblings { parts } => parts
            .iter()
            .all(|p| linear_decodes_over_f32_activations(&p.spec)),
        _ => false,
    }
}

/// Inputs a one-row kernel over FP32 activations keeps in a block's shared memory.
const F32_GEMV_MAX_K: usize = 96 * 1024 / 4;

/// `exec_linear_gemv_m1` over FP32 activations, for layers `linear_decodes_over_f32_activations`
/// holds for: `out = linear(act(x)) (+ residual)` for one row, with the residual and the output
/// FP32 and nothing in between rounded. `x` is FP32, or FP16 with `x_is_f16`, as attention
/// writes it; `x_f32_tmp` then holds `in_features` FP32 values for a layer no one-row kernel
/// reads, which goes through `exec_linear`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_gemv_m1_f32(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    x_is_f16: bool,
    x_f32_tmp: *mut f32,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    residual_f32: *mut f32,
    out_f32: *mut f32,
    scratch: &LinearScratch,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    let base_u8 = blob_gpu_base as *const u8;
    let act_mode = match input_act {
        InputAct::None => 0,
        InputAct::SwiGlu => 1,
        InputAct::RmsNorm => 2,
        InputAct::GeluTanh => 3,
    };
    let in_shared_memory = k <= F32_GEMV_MAX_K || backend.computes_in_host_memory();
    match &spec.encoding {
        // Each part norms or activates the input for itself and writes its own columns.
        LinearEncoding::MixedSiblings { parts } => {
            for part in parts {
                let residual = if residual_f32.is_null() {
                    residual_f32
                } else {
                    residual_f32.add(part.col_offset)
                };
                exec_linear_gemv_m1_f32(
                    backend,
                    &part.spec,
                    blob_gpu_base,
                    x,
                    x_is_f16,
                    x_f32_tmp,
                    input_act,
                    rms_w_ptr,
                    rms_eps,
                    residual,
                    out_f32.add(part.col_offset),
                    scratch,
                )?;
            }
            return Ok(());
        }
        LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        } if in_shared_memory => {
            let w = base_u8.add(*w_off) as *const c_void;
            crate::weights_in_use(w, stream)?;
            dk_gemv_fused_f32(
                x,
                i32::from(x_is_f16),
                rms_w_ptr,
                rms_eps,
                w,
                bias_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null()),
                residual_f32,
                out_f32,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            return Ok(());
        }
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_out_off,
            ..
        } if in_shared_memory => {
            crate::weights_in_use(base_u8.add(*w_blocks_off) as *const c_void, stream)?;
            if dk_gguf_gemv_fused_f32(
                x,
                i32::from(x_is_f16),
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_blocks_off),
                *ggml_type,
                bias_out_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null()),
                residual_f32,
                out_f32,
                n as i32,
                k as i32,
                act_mode,
                stream,
            ) {
                return Ok(());
            }
        }
        _ => {}
    }
    let x_f32 = if x_is_f16 {
        let values = if input_act == InputAct::SwiGlu { 2 * k } else { k };
        dk_cast_f16_to_f32(x, x_f32_tmp, values as i64, stream);
        x_f32_tmp as *const c_void
    } else {
        x
    };
    let epilogue = if residual_f32.is_null() {
        EpilogueMode::None
    } else {
        EpilogueMode::AddResidual
    };
    exec_linear(
        backend,
        spec,
        blob_gpu_base,
        x_f32,
        1,
        DType::F32,
        input_act,
        rms_w_ptr,
        rms_eps,
        epilogue,
        residual_f32 as *mut c_void,
        std::ptr::null(),
        std::ptr::null(),
        out_f32 as *mut c_void,
        scratch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn grouped_projection_preserves_live_rows_and_fp32_bias() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(4 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        // One full 4608-column tile and a 128-column tail with the original row stride.
        let (m, n, k) = (516, 4736, 5376);
        let rows = m * k;
        let weight = rows + m * 4;
        let scales = weight + n * k * 6 / 8;
        let channels = scales + n * k / 32;
        let bias = channels + n * 4;
        let out = bias + n * 4;
        let gate = out + m * n * 2;
        let segments = gate + 2 * n * 4;
        let tile = segments + m * 4;
        let capacity = 4608 * k;
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, tile + capacity + 256)?;
        let stream = be.compute_stream();
        // Every W6 code is 33 (+1). The product is -1, so rounding the bias to BF16 loses the result.
        let mut packed = vec![0x11u8; n * k * 6 / 8];
        for row in packed.chunks_exact_mut(k * 6 / 8) {
            row[k / 2..].fill(0xaa);
        }
        ws.upload_slice(0, &vec![-1i8; m * k], stream)?;
        ws.upload_slice(rows, &vec![1.0f32 / k as f32; m], stream)?;
        ws.upload_slice(weight, &packed, stream)?;
        ws.upload_slice(scales, &vec![0x38u8; n * k / 32], stream)?;
        ws.upload_slice(channels, &vec![1.0f32; n], stream)?;
        ws.upload_slice(bias, &vec![0.999f32; n], stream)?;
        ws.upload_slice(gate, &vec![1.001f32; n], stream)?;
        ws.upload_slice(gate + n * 4, &vec![-1.0f32; n], stream)?;
        ws.upload_slice(segments, &(0..m as i32).map(|i| i % 2).collect::<Vec<_>>(), stream)?;
        // The residual cancels the rounded product, but not the FP32 sum.
        let adapter = bf16::from_f32(0.001);
        for (start, bytes, mode) in [
            (tile, capacity, EpilogueMode::None),
            (tile, capacity - 1, EpilogueMode::AddBeforeRound),
            (0, capacity, EpilogueMode::AddBeforeRound),
            (tile, capacity, EpilogueMode::AddBeforeRound),
            (tile, capacity, EpilogueMode::AddResidual),
            (tile, capacity, EpilogueMode::SegmentedGate),
        ] {
            let gated = mode == EpilogueMode::SegmentedGate;
            ws.upload_slice(out, &vec![adapter; m * n], stream)?;
            ws.upload_slice(tile + bytes, &[0x5au8; 16], stream)?;
            unsafe {
                dinkster_kernels::dk_grouped_int8_mma(
                    ws.ptr_offset(0).cast(), ws.ptr_offset(rows).cast(), ws.ptr_offset(weight).cast(),
                    ws.ptr_offset(scales).cast(), ws.ptr_offset(channels).cast(), std::ptr::null(),
                    ws.ptr_offset(bias).cast(), ws.ptr_offset(out),
                    if gated { ws.ptr_offset(gate).cast() } else { std::ptr::null() },
                    if gated { ws.ptr_offset(segments).cast() } else { std::ptr::null() },
                    ws.ptr_offset(out), DType::BF16.gemm_code(), m as i64, n as i64, k as i64,
                    32, 6, mode as i32, ws.ptr_offset(start).cast(), bytes, stream,
                )?;
            }
            be.sync_compute()?;
            assert_eq!(ws.download_vec::<u8>(tile + bytes, 16)?, [0x5a; 16]);
            for (i, row) in ws.download_vec::<bf16>(out, m * n)?.chunks_exact(n).enumerate() {
                let expected = match mode {
                    EpilogueMode::None => bf16::from_f32(0.999 - 1.0),
                    EpilogueMode::AddBeforeRound => bf16::from_f32((0.999 - 1.0) + adapter.to_f32()),
                    EpilogueMode::AddResidual => bf16::ZERO,
                    EpilogueMode::SegmentedGate if i % 2 == 0 => bf16::ZERO,
                    EpilogueMode::SegmentedGate => bf16::from_f32(2.0 * adapter.to_f32()),
                    _ => unreachable!(),
                };
                assert!(row.iter().all(|&v| v == expected));
            }
        }
        Ok(())
    }

    /// A layer of one output with a bias and many inputs runs, with dense weights and with
    /// FP8 weights decoded whole. Some GPUs have no algorithm that rounds such a product
    /// once, and it then runs with one that sums in parts. Every row holds three ones and
    /// the weights and the bias are ones, so every output is 4 either way.
    #[test]
    fn a_layer_of_one_output_with_a_bias_runs() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(1 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let stream = be.compute_stream();
        let (m, k) = (64usize, 12288usize);
        let mut row = vec![bf16::ZERO; k];
        for at in [0, k / 2, k - 1] {
            row[at] = bf16::ONE;
        }
        let o_w = m * k * 2;
        let o_fp8 = o_w + k * 2;
        let o_scale = o_fp8 + k;
        let o_bias = o_scale + 256;
        let o_out = o_bias + 256;
        let o_decoded = o_out + 256;
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, o_decoded + k * 2 + m * k * 2)?;
        ws.upload_slice(0, &row.repeat(m), stream)?;
        ws.upload_slice(o_w, &vec![bf16::ONE; k], stream)?;
        // 0x38 is one in FP8 E4M3.
        ws.upload_slice(o_fp8, &vec![0x38u8; k], stream)?;
        ws.upload_slice(o_scale, &[1.0f32], stream)?;
        ws.upload_slice(o_bias, &[bf16::ONE], stream)?;
        let scratch = LinearScratch {
            q_act_i8: std::ptr::null_mut(),
            row_scales: std::ptr::null_mut(),
            c_i32: ws.ptr_offset(o_decoded).cast(),
            act_buf: ws.ptr_offset(o_decoded + k * 2),
        };
        for encoding in [
            LinearEncoding::Dense { dtype: DType::BF16, w_off: o_w, bias_off: Some(o_bias) },
            LinearEncoding::Fp8E4M3 {
                w_off: o_fp8,
                w_scale_f32_off: o_scale,
                w_scale_is_scalar: true,
                input_scale_f32_off: None,
                bias_f32_off: None,
                bias_out_off: Some(o_bias),
                full_precision_mm: true,
                svd: None,
            },
        ] {
            let spec = LinearSpec { out_features: 1, in_features: k, encoding };
            unsafe {
                exec_linear(
                    &be,
                    &spec,
                    ws.ptr_offset(0),
                    ws.ptr_offset(0),
                    m,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(o_out),
                    &scratch,
                )?;
            }
            be.sync_compute()?;
            let got = ws.download_vec::<bf16>(o_out, m)?;
            assert!(got.iter().all(|v| v.to_f32() == 4.0), "{:?}: {got:?}", spec.encoding);
        }
        Ok(())
    }

    #[test]
    fn fp8_column_tiles_leave_the_next_activation_intact() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(4 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        // A 24 MiB weight tile produces 12 MiB of output here. Leave padding
        // beyond the sentinel so even a regression stays inside the allocation.
        let (m, k, n) = (2048, 4096, 4112);
        let scale = k * n;
        let x = scale + 256;
        let out = x + m * k * 2;
        let scratch = out + m * n * 2;
        let next = scratch + (32 << 20);
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, next + (16 << 20))?;
        let stream = be.compute_stream();
        let sentinel = [0x5au8; 256];
        ws.upload_slice(0, &vec![0x38u8; k * n], stream)?; // E4M3 1.0
        ws.upload_slice(scale, &[1.0f32], stream)?;
        ws.upload_slice(x, &vec![bf16::ONE; m * k], stream)?;
        ws.upload_slice(next, &sentinel, stream)?;
        let spec = LinearSpec {
            in_features: k,
            out_features: n,
            encoding: LinearEncoding::Fp8E4M3 {
                w_off: 0,
                w_scale_f32_off: scale,
                w_scale_is_scalar: true,
                input_scale_f32_off: None,
                bias_f32_off: None,
                bias_out_off: None,
                full_precision_mm: true,
                svd: None,
            },
        };
        unsafe {
            exec_linear(
                &be,
                &spec,
                ws.ptr_offset(0),
                ws.ptr_offset(x),
                m,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(out),
                &LinearScratch {
                    q_act_i8: std::ptr::null_mut(),
                    row_scales: std::ptr::null_mut(),
                    c_i32: ws.ptr_offset(scratch).cast(),
                    act_buf: ws.ptr_offset(next),
                },
            )?;
        }
        be.sync_compute()?;
        assert_eq!(ws.download_vec::<u8>(next, sentinel.len())?, sentinel);
        assert!(ws
            .download_vec::<bf16>(out, m * n)?
            .iter()
            .all(|x| x.to_f32() == k as f32));
        Ok(())
    }

    /// An FP8 product gives a row the same output whatever rows are multiplied beside it, so
    /// GPUs that each hold a share of a sequence compute what one computes for all of it. At
    /// 64 outputs the type's default plan sums in parts for 512 rows and not for 1024.
    #[test]
    fn an_fp8_product_gives_a_row_the_same_output_beside_other_rows() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(1 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let stream = be.compute_stream();
        let (m, n, k) = (1024usize, 64usize, 3072usize);
        let mut state = 2374u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        // FP8 E4M3 weights from 1/8 to 15 of either sign, and inputs from -2 to 2.
        let weights: Vec<u8> =
            (0..n * k).map(|_| (next() & 0x80 | (4 + (next() >> 3) % 7) << 3 | next() & 7) as u8).collect();
        let rows: Vec<bf16> =
            (0..m * k).map(|_| bf16::from_f32(next() as f32 / (1u32 << 22) as f32 - 2.0)).collect();
        let o_scales = n * k;
        let o_x = o_scales + 256;
        let o_out = o_x + m * k * 2;
        let o_fp8_rows = o_out + m * n * 2;
        let o_act = o_fp8_rows + m * k + 256;
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, o_act + m * k * 2)?;
        ws.upload_slice(0, &weights, stream)?;
        // The weight scale, then the stored input scale.
        ws.upload_slice(o_scales, &[0.01f32, 0.02], stream)?;
        let spec = LinearSpec {
            out_features: n,
            in_features: k,
            encoding: LinearEncoding::Fp8E4M3 {
                w_off: 0,
                w_scale_f32_off: o_scales,
                w_scale_is_scalar: true,
                input_scale_f32_off: Some(o_scales + 4),
                bias_f32_off: None,
                bias_out_off: None,
                full_precision_mm: false,
                svd: None,
            },
        };
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(o_fp8_rows).cast(),
            row_scales: ws.ptr_offset(o_fp8_rows + m * k).cast(),
            c_i32: std::ptr::null_mut(),
            act_buf: ws.ptr_offset(o_act),
        };
        let run = |share: std::ops::Range<usize>| -> Result<Vec<bf16>> {
            ws.upload_slice(o_x, &rows[share.start * k..share.end * k], stream)?;
            unsafe {
                exec_linear(
                    &be,
                    &spec,
                    ws.ptr_offset(0),
                    ws.ptr_offset(o_x),
                    share.len(),
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(o_out),
                    &scratch,
                )?;
            }
            be.sync_compute()?;
            ws.download_vec::<bf16>(o_out, share.len() * n)
        };
        let together = run(0..m)?;
        let mut shares = run(0..m / 2)?;
        shares.extend(run(m / 2..m)?);
        let differing = together.iter().zip(&shares).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differing, 0, "of {} outputs", m * n);
        Ok(())
    }

    /// A BF16 layer rounds once, after its whole dot product, with dense weights and with
    /// FP8, MXFP8, NVFP4 and GGUF weights decoded whole to BF16. Every input row holds 4096
    /// and 1 in its first half and 1, -4096 and 1 in its second, and the weights are ones, so
    /// every product is 3; a half's sum rounded to BF16 on its own loses its ones, and the
    /// type's default plan sums the halves apart at this size. Written, and added to a
    /// residual after and before rounding, without and with a bias. MXFP8 runs a row count
    /// that no GPU multiplies natively.
    #[test]
    fn a_bf16_layer_rounds_after_its_whole_dot_product() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(4 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (m, n, k) = (384usize, 4096usize, 4096usize);
        let mut row = vec![bf16::ZERO; k];
        row[0] = bf16::from_f32(4096.0);
        row[1] = bf16::ONE;
        row[k / 2] = bf16::ONE;
        row[k - 2] = bf16::from_f32(-4096.0);
        row[k - 1] = bf16::ONE;
        let (o_w, o_b) = (m * k * 2, m * k * 2 + n * k * 2);
        let o_out = o_b + n * 2;
        let o_act = o_out + m * n * 2;
        let o_fp8 = o_act + m * n * 2;
        let o_scale = o_fp8 + n * k;
        let o_e8m0 = o_scale + 256;
        let o_fp4 = o_e8m0 + n * k / 32;
        let o_ue4m3 = o_fp4 + n * k / 2;
        let o_scale2 = o_ue4m3 + n * k / 16;
        let o_q8 = o_scale2 + n * 4;
        let o_decoded = o_q8 + n * k / 32 * 34;
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, o_decoded + n * k * 2).unwrap();
        let s = be.compute_stream();
        ws.upload_slice(0, &row.repeat(m), s).unwrap();
        ws.upload_slice(o_w, &vec![bf16::ONE; n * k], s).unwrap();
        ws.upload_slice(o_b, &vec![bf16::ONE; n], s).unwrap();
        // 0x38 is one in FP8 E4M3.
        ws.upload_slice(o_fp8, &vec![0x38u8; n * k], s).unwrap();
        ws.upload_slice(o_scale, &[1.0f32], s).unwrap();
        // MXFP8 reads the FP8 ones with a scale of two to the power zero for every 32.
        ws.upload_slice(o_e8m0, &vec![127u8; n * k / 32], s).unwrap();
        // NVFP4: two ones a byte, a scale of one in UE4M3 for every 16 and one for every output.
        ws.upload_slice(o_fp4, &vec![0x22u8; n * k / 2], s).unwrap();
        ws.upload_slice(o_ue4m3, &vec![0x38u8; n * k / 16], s).unwrap();
        ws.upload_slice(o_scale2, &vec![1.0f32; n], s).unwrap();
        // GGUF Q8_0: for every 32 weights an FP16 scale of one, then 32 int8 ones.
        let mut q8 = half::f16::ONE.to_le_bytes().to_vec();
        q8.extend([1u8; 32]);
        ws.upload_slice(o_q8, &q8.repeat(n * k / 32), s).unwrap();
        let scratch = LinearScratch {
            q_act_i8: std::ptr::null_mut(),
            row_scales: std::ptr::null_mut(),
            c_i32: ws.ptr_offset(o_decoded).cast(),
            act_buf: ws.ptr_offset(o_act),
        };
        let mut wrong = Vec::new();
        for (weights, bias_off, bias) in ["dense", "FP8", "MXFP8", "NVFP4", "GGUF"]
            .into_iter()
            .flat_map(|weights| [(weights, None, 0.0), (weights, Some(o_b), 1.0)])
        {
            let encoding = match weights {
                "dense" => LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off: o_w,
                    bias_off,
                },
                "FP8" => LinearEncoding::Fp8E4M3 {
                    w_off: o_fp8,
                    w_scale_f32_off: o_scale,
                    w_scale_is_scalar: true,
                    input_scale_f32_off: None,
                    bias_f32_off: None,
                    bias_out_off: bias_off,
                    full_precision_mm: true,
                    svd: None,
                },
                "MXFP8" => LinearEncoding::MxFp8 {
                    w_e4m3_off: o_fp8,
                    scale_e8m0_off: o_e8m0,
                    swizzled_scale_off: o_e8m0,
                    bias_f32_off: None,
                    bias_out_off: bias_off,
                    svd: None,
                },
                "NVFP4" => LinearEncoding::NvFp4 {
                    w_fp4_off: o_fp4,
                    sfb_ue4m3_off: o_ue4m3,
                    w_scale2_f32_off: o_scale2,
                    pre_quant_scale_off: None,
                    bias_f32_off: None,
                    bias_out_off: bias_off,
                    full_precision_mm: true,
                    svd: None,
                },
                _ => LinearEncoding::Gguf {
                    ggml_type: dinkster_safetensors::gguf::GGML_TYPE_Q8_0,
                    w_blocks_off: o_q8,
                    bias_f32_off: None,
                    bias_out_off: bias_off,
                },
            };
            // A GPU that multiplies MXFP8 natively does so for rows in whole thirty-twos.
            let m = if weights == "MXFP8" { m - 4 } else { m };
            let spec = LinearSpec {
                out_features: n,
                in_features: k,
                encoding,
            };
            for (epilogue, residual) in [
                (EpilogueMode::None, 0.0),
                (EpilogueMode::AddResidual, 2.0),
                (EpilogueMode::AddBeforeRound, 2.0),
            ] {
                ws.upload_slice(o_out, &vec![bf16::from_f32(2.0); m * n], s)
                    .unwrap();
                unsafe {
                    exec_linear(
                        &be,
                        &spec,
                        ws.ptr_offset(0),
                        ws.ptr_offset(0),
                        m,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        epilogue,
                        ws.ptr_offset(o_out),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(o_out),
                        &scratch,
                    )
                    .unwrap();
                }
                be.sync_compute().unwrap();
                let want = 3.0 + bias + residual;
                let got = ws.download_vec::<bf16>(o_out, m * n).unwrap();
                if let Some(first) = got.iter().find(|v| v.to_f32() != want) {
                    let off = got.iter().filter(|v| v.to_f32() != want).count();
                    wrong.push(format!(
                        "{weights} weights, {epilogue:?} with bias {bias}: {off} of {} outputs are not {want}, the first is {first}",
                        m * n
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// An MXFP8 product a GPU multiplies natively gives a row the same output whatever rows
    /// are multiplied beside it, so GPUs that each hold a share of a sequence compute what
    /// one computes for all of it. The type's default plan sums in parts at some row counts
    /// and not at others. A GPU without the native product has nothing to check here.
    #[test]
    fn an_mxfp8_product_gives_a_row_the_same_output_beside_other_rows() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(1 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let stream = be.compute_stream();
        let (m, n, k) = (512usize, 3072usize, 12288usize);
        let mut state = 2374u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        // FP8 E4M3 weights from 1/8 to 15 of either sign, and inputs from -2 to 2.
        let weights: Vec<u8> =
            (0..n * k).map(|_| (next() & 0x80 | (4 + (next() >> 3) % 7) << 3 | next() & 7) as u8).collect();
        let rows: Vec<bf16> =
            (0..m * k).map(|_| bf16::from_f32(next() as f32 / (1u32 << 22) as f32 - 2.0)).collect();
        let bias: Vec<bf16> = (0..n).map(|_| bf16::from_f32(next() as f32 / (1u32 << 22) as f32 - 2.0)).collect();
        let o_e8m0 = n * k;
        let o_bias = o_e8m0 + n * k / 32;
        let o_x = o_bias + n * 2;
        let o_out = o_x + m * k * 2;
        let o_fp8_rows = o_out + m * n * 2;
        let o_act = o_fp8_rows + m * k;
        let o_scratch = o_act + m * k * 2;
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, o_scratch + n * k * 2)?;
        ws.upload_slice(0, &weights, stream)?;
        // A scale of two to the power zero for every 32 weights, in either order of blocks.
        ws.upload_slice(o_e8m0, &vec![127u8; n * k / 32], stream)?;
        ws.upload_slice(o_bias, &bias, stream)?;
        let spec = LinearSpec {
            out_features: n,
            in_features: k,
            encoding: LinearEncoding::MxFp8 {
                w_e4m3_off: 0,
                scale_e8m0_off: o_e8m0,
                swizzled_scale_off: o_e8m0,
                bias_f32_off: None,
                bias_out_off: Some(o_bias),
                svd: None,
            },
        };
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(o_fp8_rows).cast(),
            row_scales: std::ptr::null_mut(),
            c_i32: ws.ptr_offset(o_scratch).cast(),
            act_buf: ws.ptr_offset(o_act),
        };
        // The library has a plan for the product only on a GPU that multiplies it natively.
        let native = unsafe {
            be.gemm_mxfp8_bf16_raw(
                ws.ptr_offset(o_fp8_rows),
                ws.ptr_offset(0),
                ws.ptr_offset(o_e8m0),
                ws.ptr_offset(o_e8m0),
                ws.ptr_offset(o_bias),
                ws.ptr_offset(o_out),
                m / 2,
                n,
                k,
                1.0,
                0.0,
            )
        };
        be.sync_compute()?;
        if native.is_err() {
            return Ok(());
        }
        let run = |share: std::ops::Range<usize>| -> Result<Vec<bf16>> {
            ws.upload_slice(o_x, &rows[share.start * k..share.end * k], stream)?;
            unsafe {
                exec_linear(
                    &be,
                    &spec,
                    ws.ptr_offset(0),
                    ws.ptr_offset(o_x),
                    share.len(),
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(o_out),
                    &scratch,
                )?;
            }
            be.sync_compute()?;
            ws.download_vec::<bf16>(o_out, share.len() * n)
        };
        let together = run(0..m)?;
        let mut shares = run(0..m / 2)?;
        shares.extend(run(m / 2..m)?);
        let differing = together.iter().zip(&shares).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differing, 0, "of {} outputs", m * n);
        Ok(())
    }

    /// Ranks that each hold a share of a sequence give an MXFP8 layer the rows of the
    /// unsplit call, and the layer multiplies a share as it multiplies all of the sequence:
    /// natively where the unsplit rows are whole thirty-twos, whatever rows the share
    /// holds, and decoded where they are not, even if the share's are. The two products
    /// differ in most outputs, so only then are the shares the rows one GPU computes. A
    /// call that is not a share multiplies by its own rows, as it did. A GPU without the
    /// native product decodes everything and has nothing to check here.
    #[test]
    fn an_mxfp8_share_multiplies_as_the_unsplit_call_does() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(1 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let stream = be.compute_stream();
        let (most, n, k) = (4096usize, 1024usize, 2048usize);
        let mut state = 2374u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        // FP8 E4M3 weights from 1/8 to 15 of either sign, and values from -2 to 2.
        let weights: Vec<u8> =
            (0..n * k).map(|_| (next() & 0x80 | (4 + (next() >> 3) % 7) << 3 | next() & 7) as u8).collect();
        let mut values = |count: usize| -> Vec<bf16> {
            (0..count).map(|_| bf16::from_f32(next() as f32 / (1u32 << 22) as f32 - 2.0)).collect()
        };
        let rows = values(most * k);
        let residual = values(most * n);
        let bias = values(n);
        let norm: Vec<bf16> = values(k).iter().map(|v| bf16::from_f32(1.0 + v.to_f32() / 16.0)).collect();
        let align = |bytes: usize| (bytes + 4095) & !4095;
        let mut at = 0usize;
        let mut place = |bytes: usize| {
            let o = at;
            at += align(bytes);
            o
        };
        let o_e8m0 = place(n * k) + n * k;
        place(n * k / 32);
        let o_bias = place(n * 2);
        let o_norm = place(k * 2);
        let o_x = place(most * k * 2);
        let o_residual = place(most * n * 2);
        let o_out = place(most * n * 2);
        let o_fp8_rows = place(most * k);
        // The activated rows, and behind them the product an epilogue finishes.
        let o_act = place(align(most * k * 2) + most * n * 2);
        // What every caller gives a layer that decodes its weights.
        let o_scratch = place(DEQUANT_SCRATCH_BYTES);
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, at)?;
        ws.upload_slice(0, &weights, stream)?;
        // A scale of two to the power zero for every 32 weights, in either order of blocks.
        ws.upload_slice(o_e8m0, &vec![127u8; n * k / 32], stream)?;
        ws.upload_slice(o_bias, &bias, stream)?;
        ws.upload_slice(o_norm, &norm, stream)?;
        // The layer of `outputs` outputs from the weights' row `first` on.
        let layer = |first: usize, outputs: usize| LinearSpec {
            out_features: outputs,
            in_features: k,
            encoding: LinearEncoding::MxFp8 {
                w_e4m3_off: first * k,
                scale_e8m0_off: o_e8m0,
                swizzled_scale_off: o_e8m0,
                bias_f32_off: None,
                bias_out_off: Some(o_bias + first * 2),
                svd: None,
            },
        };
        let spec = layer(0, n);
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(o_fp8_rows).cast(),
            row_scales: std::ptr::null_mut(),
            c_i32: ws.ptr_offset(o_scratch).cast(),
            act_buf: ws.ptr_offset(o_act),
        };
        if be.prewarm_gemm(32, n, k, 6, true).is_err() {
            return Ok(());
        }
        let queue = |spec: &LinearSpec, rows: LinearRows, act: InputAct, epilogue: EpilogueMode| unsafe {
            let residual = match epilogue {
                EpilogueMode::None => std::ptr::null_mut(),
                _ => ws.ptr_offset(o_residual),
            };
            exec_linear(
                &be,
                spec,
                ws.ptr_offset(0),
                ws.ptr_offset(o_x),
                rows,
                DType::BF16,
                act,
                ws.ptr_offset(o_norm),
                1e-6,
                epilogue,
                residual,
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(o_out),
                &scratch,
            )
        };
        let hold = |held: &std::ops::Range<usize>| -> Result<()> {
            ws.upload_slice(o_x, &rows[held.start * k..held.end * k], stream)?;
            ws.upload_slice(o_residual, &residual[held.start * n..held.end * n], stream)
        };
        // The outputs of `held` rows multiplied as a share of `unsplit` rows, or as a call
        // of their own without it.
        let run_layer = |spec: &LinearSpec, held: std::ops::Range<usize>, unsplit: Option<usize>, act, epilogue| {
            hold(&held)?;
            let rows = unsplit.map_or(held.len().into(), |unsplit| LinearRows::share_of(held.len(), unsplit));
            queue(spec, rows, act, epilogue)?;
            be.sync_compute()?;
            ws.download_vec::<bf16>(o_out, held.len() * n)
        };
        let run = |held, unsplit, act, epilogue| run_layer(&spec, held, unsplit, act, epilogue);
        let bits = |outputs: &[bf16]| outputs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for act in [InputAct::None, InputAct::GeluTanh, InputAct::RmsNorm] {
            for epilogue in [EpilogueMode::None, EpilogueMode::AddResidual, EpilogueMode::AddBeforeRound] {
                let case = format!("{act:?}, {epilogue:?}");
                // 4096 rows multiply natively and 4095 decoded.
                let native = bits(&run(0..most, None, act, epilogue)?);
                let decoded = bits(&run(0..most - 1, None, act, epilogue)?);
                let of = |whole: &[u16], held: &std::ops::Range<usize>| whole[held.start * n..held.end * n].to_vec();
                assert_ne!(native[..n], decoded[..n], "{case}: one product for both row counts");
                // Three ranks hold 1366 rows of the 4096 each, the last two of padding;
                // shares of 24 rows and of one have no whole thirty-two.
                for held in [0..1366, 1366..2732, 2732..most, most - 24..most, most - 1..most] {
                    let share = bits(&run(held.clone(), Some(most), act, epilogue)?);
                    assert!(share == of(&native, &held), "{case}: rows {held:?} of {most}");
                }
                // Two ranks hold 2048 of the 4095, the last one of padding.
                for held in [0..2048, 2048..most - 1, most - 2..most - 1] {
                    let share = bits(&run(held.clone(), Some(most - 1), act, epilogue)?);
                    assert!(share == of(&decoded, &held), "{case}: rows {held:?} of {}", most - 1);
                }
                // Calls of the same lengths that are not shares.
                let alone = bits(&run(0..1366, None, act, epilogue)?);
                assert!(alone == of(&decoded, &(0..1366)), "{case}: 1366 rows alone");
                let alone = bits(&run(0..2048, None, act, epilogue)?);
                assert!(alone == of(&native, &(0..2048)), "{case}: 2048 rows alone");
            }
        }

        // Layers that share an input pass the unsplit rows on to each of them.
        let part = |first: usize| MixedSiblingPart { col_offset: first, spec: layer(first, n / 2) };
        let siblings = LinearSpec {
            out_features: n,
            in_features: k,
            encoding: LinearEncoding::MixedSiblings { parts: vec![part(0), part(n / 2)] },
        };
        let plain = (InputAct::None, EpilogueMode::None);
        let native = bits(&run_layer(&siblings, 0..most, None, plain.0, plain.1)?);
        let share = bits(&run_layer(&siblings, 0..1366, Some(most), plain.0, plain.1)?);
        assert!(share == native[..1366 * n], "siblings");

        // A share recorded in a graph multiplies the same each time the graph runs.
        let held = 1366..2732;
        let expected = bits(&run(held.clone(), Some(most), InputAct::GeluTanh, EpilogueMode::None)?);
        be.begin_graph_capture()?;
        let queued =
            queue(&spec, LinearRows::share_of(held.len(), most), InputAct::GeluTanh, EpilogueMode::None);
        let graph = be.end_graph_capture()?;
        queued?;
        for pass in 0..2 {
            ws.upload_slice(o_out, &vec![0u16; held.len() * n], stream)?;
            be.launch_graph(&graph)?;
            be.sync_compute()?;
            let replayed = bits(&ws.download_vec::<bf16>(o_out, held.len() * n)?);
            assert!(replayed == expected, "pass {pass} of the recorded share");
        }
        Ok(())
    }

    /// A residual of 0.3 of the BF16 step at each output survives `AddBeforeRound`: the sum
    /// rounds once, so part of the outputs move one step away from zero and none move
    /// further. Added after the layer rounds, it would move none. For a dense layer without
    /// and with a bias, and an int8 one.
    #[test]
    fn a_residual_below_the_bf16_step_survives_adding_before_rounding() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(4 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        // More rows than one run of the FP32 sum holds for the dense layer with a bias.
        let (m, n, k) = (4160usize, 1024usize, 256usize);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let x: Vec<bf16> = (0..m * k).map(|_| bf16::from_f32(next())).collect();
        let dense_w: Vec<bf16> = (0..n * k).map(|_| bf16::from_f32(next() * 0.1)).collect();
        let int8_w: Vec<i8> = (0..n * k).map(|_| (next() * 254.0) as i8).collect();
        let scale: Vec<f32> = (0..n).map(|r| 0.001 + (r % 5) as f32 * 0.0003).collect();
        let bias: Vec<bf16> = (0..n).map(|_| bf16::from_f32(next())).collect();
        let bias_f32: Vec<f32> = bias.iter().map(|b| b.to_f32()).collect();

        let align = |b: usize| (b + 4095) & !4095;
        let mut at = 0usize;
        let mut place = |bytes: usize| {
            let o = at;
            at += align(bytes);
            o
        };
        let (o_x, o_dw, o_iw, o_sc, o_b, o_bf) = (
            place(m * k * 2),
            place(n * k * 2),
            place(n * k),
            place(n * 4),
            place(n * 2),
            place(n * 4),
        );
        let (o_base, o_out, o_q, o_rs, o_c, o_act) = (
            place(m * n * 2),
            place(m * n * 2),
            place(m * k),
            place(m * 4),
            place((m * n * 4).max(32 << 20)),
            place(m * k * 8 + m * n * 4),
        );
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, at).unwrap();
        let s = be.compute_stream();
        ws.upload_slice(o_x, &x, s).unwrap();
        ws.upload_slice(o_dw, &dense_w, s).unwrap();
        ws.upload_slice(o_iw, &int8_w, s).unwrap();
        ws.upload_slice(o_sc, &scale, s).unwrap();
        ws.upload_slice(o_b, &bias, s).unwrap();
        ws.upload_slice(o_bf, &bias_f32, s).unwrap();
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(o_q) as *mut i8,
            row_scales: ws.ptr_offset(o_rs) as *mut f32,
            c_i32: ws.ptr_offset(o_c) as *mut i32,
            act_buf: ws.ptr_offset(o_act),
        };
        let specs = [
            LinearSpec {
                out_features: n,
                in_features: k,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off: o_dw,
                    bias_off: None,
                },
            },
            LinearSpec {
                out_features: n,
                in_features: k,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off: o_dw,
                    bias_off: Some(o_b),
                },
            },
            LinearSpec {
                out_features: n,
                in_features: k,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: 256,
                    w_off: o_iw,
                    scale_off: o_sc,
                    scale_is_scalar: false,
                    bias_f32_off: Some(o_bf),
                    bias_out_off: Some(o_b),
                },
            },
        ];
        let run = |spec: &LinearSpec, epilogue: EpilogueMode, out: usize| unsafe {
            exec_linear(
                &be,
                spec,
                ws.ptr_offset(0),
                ws.ptr_offset(o_x),
                m,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                epilogue,
                ws.ptr_offset(out),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(out),
                &scratch,
            )
            .unwrap();
            be.sync_compute().unwrap();
            ws.download_vec::<bf16>(out, m * n).unwrap()
        };
        for spec in &specs {
            let base = run(spec, EpilogueMode::None, o_base);
            // 0.3 of the step from each rounded output to the next BF16 value away from zero.
            let residual: Vec<bf16> = base
                .iter()
                .map(|b| {
                    let up = bf16::from_bits(b.to_bits() + 1);
                    bf16::from_f32((up.to_f32() - b.to_f32()) * 0.3)
                })
                .collect();
            ws.upload_slice(o_out, &residual, s).unwrap();
            let got = run(spec, EpilogueMode::AddBeforeRound, o_out);
            let mut moved = 0usize;
            for i in 0..m * n {
                // Sign and magnitude: a step away from zero adds one to the bits.
                let step = got[i].to_bits() as i32 - base[i].to_bits() as i32;
                assert!(
                    step == 0 || step == 1,
                    "{:?}: output {i} moved {step} steps",
                    spec.encoding
                );
                moved += step as usize;
            }
            assert!(
                (m * n / 8..=m * n / 2).contains(&moved),
                "{:?}: {moved} of {} outputs moved up a step",
                spec.encoding,
                m * n
            );
        }
    }
}
