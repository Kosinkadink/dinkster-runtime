//! Sol-Attn and Spark-Attn block-sparse attention (`cuda/ck/sage_attention/sol_attn*.cu`): the
//! q/k/v entry points `launch_sol_attn`, `launch_sol_attn_strided` and
//! `launch_spark_attn_strided`, and the workspace sizes their callers allocate.
//!
//! The stages run in the CUDA order (preprocess -> vtranspose -> [summary] -> [top-k scores ->
//! threshold] -> route -> exact; Spark-Reblock's row order before them) over the caller's
//! workspace, carved exactly like CUDA's `sol_attn_plan`, so the sizes match CUDA's and nothing
//! else is allocated. `sol.cl` documents the carrier layouts inside the slots.
//!
//! Not ported: token routing (`n_tok` > 0; no caller passes it, so `sol_attn_workspace_bytes`
//! reports an unsatisfiable size for it and the launchers panic) and the chunked producer path
//! (`sol_producer_*`, `sol_attn_reorder`, `launch_sol_attn_core`, which no caller uses on XPU).
//! Shapes and options CUDA rejects with an exception panic here with the same message.

use super::run;
use super::runtime::{self, Arg, Program};
use std::ffi::c_void;

/// Correctly rounded division and square root, as CUDA compiles them by default, so the
/// quantization scales and their reciprocals are the IEEE results.
static SOL: Program = Program {
    name: "sol.cl",
    source: concat!(include_str!("common.cl"), "\n", include_str!("sol.cl")),
    options: "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
};

/// The same source with 256 registers per thread, for `sol_route` and `sol_exact`: their row
/// state, score tiles and accumulators spill at 128.
static SOL_256: Program = Program {
    name: "sol.cl (256 GRF)",
    source: concat!(include_str!("common.cl"), "\n", include_str!("sol.cl")),
    options: "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread",
};

const HD: usize = 128;
const BLK: usize = 64;

fn align_slot(n: usize) -> usize {
    (n + 127) & !127
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// The CUDA workspace carve-up (`Plan` in sol_attn.cu) without token routing: the slot order and
/// sizes match CUDA's at `n_tok` 0, so a workspace sized by either backend fits the other.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    pub tp: usize,
    pub ntb: usize,
    pub npad: usize,
    pub nq: usize,
    pub qi: usize,
    pub qs: usize,
    pub ki: usize,
    pub ksb: usize,
    pub vti: usize,
    pub vsc: usize,
    pub kci: usize,
    pub kcs: usize,
    pub vct: usize,
    pub thr: usize,
    pub idx: usize,
    pub cnt: usize,
    pub cen8: usize,
    pub cens: usize,
    pub o_part: usize,
    pub m_part: usize,
    pub l_part: usize,
    pub qmean: usize,
    pub tok_bits: usize,
    pub ski: usize,
    pub sksb: usize,
    pub svt: usize,
    pub scratch: usize,
    pub total: usize,
    pub stage: usize,
}

impl Plan {
    pub(crate) fn new(b: usize, t: usize, tk: usize, h: usize) -> Plan {
        let ntb = tk.div_ceil(BLK);
        let tp = ntb * BLK;
        let npad = ntb.div_ceil(64) * 64;
        let nq = t.div_ceil(BLK);
        let bh = b * h;
        let tok = b * t * h;
        let w = ntb.div_ceil(32);
        let mut o = 0usize;
        let mut take = |bytes: usize| {
            let s = o;
            o = align_slot(o + bytes);
            s
        };
        let qi = take(tok * HD);
        let qs = take(tok * 4);
        let ki = take(bh * tp * HD);
        let ksb = take(bh * tp * 8);
        let vti = take(bh * HD * tp);
        let vsc = take(bh * HD * 4);
        let kci = take(bh * npad * HD);
        let kcs = take(bh * npad * 4);
        let vct = take(bh * HD * npad * 2);
        let thr = take(bh * nq * 4);
        let idx = take(bh * nq * ntb * 2);
        let cnt = take(bh * nq * 4);
        let cen8 = take(bh * nq * HD);
        let cens = take(bh * nq * 4);
        let o_part = take(bh * nq * HD * 2);
        let m_part = take(bh * nq * 4);
        let l_part = take(bh * nq * 4);
        let _stats_v = take(bh * HD * 4);
        let qmean = take(bh * nq * HD * 4);
        let _v_row = take(0);
        let _tok_ref = take(0);
        let tok_bits = take(bh * nq * w * 4);
        // the remaining token-routing slots are empty at n_tok 0
        let ski = take(bh * npad * HD);
        let sksb = take(bh * npad * 8);
        let svt = take(bh * HD * npad);
        let scratch = take((bh * npad * HD + 3 * bh * HD) * 4);
        let total = o;
        let stage = align_slot(align_slot(align_slot(bh * tp * HD) + bh * tp * 8) + bh * tp * HD);
        Plan {
            tp,
            ntb,
            npad,
            nq,
            qi,
            qs,
            ki,
            ksb,
            vti,
            vsc,
            kci,
            kcs,
            vct,
            thr,
            idx,
            cnt,
            cen8,
            cens,
            o_part,
            m_part,
            l_part,
            qmean,
            tok_bits,
            ski,
            sksb,
            svt,
            scratch,
            total,
            stage,
        }
    }

    /// Scratch: pooled K block means, kmean, kcvar, the mean query.
    fn scratch_parts(&self, bh: usize) -> [usize; 4] {
        let kc = self.scratch;
        let kmean = kc + bh * self.npad * HD * 4;
        let kcvar = kmean + bh * HD * 4;
        let anchor = kcvar + bh * HD * 4;
        [kc, kmean, kcvar, anchor]
    }
}

/// Spark-Reblock's temporaries ahead of the Sol plan, and the row order after both (CUDA
/// `SparkReblockPlan`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SparkPlan {
    pub n_nonsink: usize,
    pub total_1024: usize,
    pub qk_mean: usize,
    pub q_dirs: usize,
    pub feat: usize,
    pub bins: usize,
    pub perm_a: usize,
    pub perm_b: usize,
    pub ord: usize,
    pub total: usize,
}

impl SparkPlan {
    pub(crate) fn new(b: usize, t: usize, h: usize, sink_tok: usize) -> SparkPlan {
        let sol = Plan::new(b, t, t, h);
        let bh = b * h;
        let n_nonsink = t.saturating_sub(sink_tok);
        let total_1024 = n_nonsink.div_ceil(1024).max(1) * 1024;
        let mut o = 0usize;
        let mut take = |bytes: usize| {
            let s = o;
            o = align_slot(o + bytes);
            s
        };
        let qk_mean = take(bh * 2 * HD * 4);
        let q_dirs = take(bh * 16 * HD * 4);
        let feat = take(bh * (n_nonsink + 1) * 16 * 2);
        let bins = take(bh * total_1024 * 2);
        let perm_a = take(bh * total_1024 * 4);
        let perm_b = take(bh * total_1024 * 4);
        let ord = align_slot(sol.total.max(o));
        let total = align_slot(ord + bh * t * 4);
        SparkPlan {
            n_nonsink,
            total_1024,
            qk_mean,
            q_dirs,
            feat,
            bins,
            perm_a,
            perm_b,
            ord,
            total,
        }
    }
}

/// CUDA's `validate_shape`, as a check.
fn shape_ok(batch: i64, seq_len: i64, key_len: i64, num_heads: i64) -> bool {
    batch > 0
        && seq_len > 0
        && key_len > 0
        && num_heads > 0
        && (seq_len.max(key_len) + BLK as i64 - 1) / BLK as i64 <= 65535
        && batch * num_heads <= 65535
}

#[track_caller]
fn validate_shape(batch: i32, seq_len: i32, key_len: i32, num_heads: i32) {
    if !shape_ok(
        batch as i64,
        seq_len as i64,
        key_len as i64,
        num_heads as i64,
    ) {
        panic!(
            "sol_attn: invalid shape (batch {batch}, query length {seq_len}, key length {key_len}, \
             {num_heads} heads): extents must be positive, at most 65535 key blocks and batch * num_heads <= 65535"
        );
    }
}

/// `(workspace_total_bytes, stage_bytes)` of `launch_sol_attn` / `launch_sol_attn_strided`,
/// equal to CUDA's at `n_tok` 0. Token routing (`n_tok` > 0) and invalid shapes have no XPU
/// launch, so they report `usize::MAX`, which makes the dispatcher decline.
pub fn sol_attn_workspace_bytes(
    batch: usize,
    seq_len: usize,
    key_len: usize,
    num_heads: usize,
    n_tok: usize,
) -> (usize, usize) {
    if n_tok != 0
        || !shape_ok(
            batch as i64,
            seq_len as i64,
            key_len as i64,
            num_heads as i64,
        )
    {
        return (usize::MAX, 0);
    }
    let p = Plan::new(batch, seq_len, key_len, num_heads);
    (align256(p.total), align256(p.stage))
}

/// Workspace bytes of `launch_spark_attn_strided`, equal to CUDA's; `usize::MAX` for an invalid
/// shape.
///
/// # Safety
/// Has no preconditions; `unsafe` matches the CUDA binding's signature.
pub unsafe fn spark_attn_workspace_bytes(batch: i32, seq_len: i32, num_heads: i32) -> usize {
    if !shape_ok(
        batch as i64,
        seq_len as i64,
        seq_len as i64,
        num_heads as i64,
    ) {
        return usize::MAX;
    }
    align256(SparkPlan::new(batch as usize, seq_len as usize, num_heads as usize, 0).total)
}

fn at(w: *mut c_void, off: usize) -> Arg {
    Arg::Ptr((w as *const u8).wrapping_add(off).cast())
}

fn grid(x: usize, y: usize) -> [u32; 3] {
    [
        u32::try_from(x).expect("sol_attn grid"),
        u32::try_from(y).expect("sol_attn grid"),
        1,
    ]
}

/// Strides (batch, token, head) in elements.
type Strides = [i64; 3];

/// Shapes and pointers shared by the stages of one call.
struct Call {
    b: usize,
    t: usize,
    tk: usize,
    h: usize,
    f16: i32,
    p: Plan,
    w: *mut c_void,
    stream: *mut c_void,
}

impl Call {
    fn bh(&self) -> usize {
        self.b * self.h
    }
    fn ws(&self, off: usize) -> Arg {
        at(self.w, off)
    }
}

/// Preprocess + V transpose (`launch_sol_preprocess`, `launch_sol_vtranspose`).
#[allow(clippy::too_many_arguments)]
unsafe fn preprocess(
    c: &Call,
    q: *const c_void,
    qs: Strides,
    k: *const c_void,
    ks: Strides,
    v: *const c_void,
    vs: Strides,
    key_bias: *const c_void,
    blen: *const c_void,
    ord: *const c_void,
    tau: f32,
    scale_log2: f32,
) {
    let p = &c.p;
    let bh = c.bh();
    let [kc, kmean, kcvar, _] = p.scratch_parts(bh);
    // pass 1 leaves each block's V |max| in the V^T slot, which vtranspose fills afterwards
    run(
        c.stream,
        &SOL,
        "sol_reduce_kv",
        grid(p.npad / 8, bh),
        [HD as u32, 1, 1],
        &[
            Arg::Ptr(k),
            Arg::Ptr(v),
            c.ws(kc),
            c.ws(p.vct),
            c.ws(p.vti),
            Arg::Ptr(blen),
            Arg::I32(c.tk as i32),
            Arg::I32(c.h as i32),
            Arg::I32(p.ntb as i32),
            Arg::I32(p.npad as i32),
            Arg::I64(ks[0]),
            Arg::I64(ks[1]),
            Arg::I64(ks[2]),
            Arg::I64(vs[0]),
            Arg::I64(vs[1]),
            Arg::I64(vs[2]),
            Arg::Ptr(ord),
            Arg::I32(c.f16),
        ],
    );
    run(
        c.stream,
        &SOL,
        "sol_pooled_stats",
        grid(bh, 1),
        [HD as u32, 1, 1],
        &[
            c.ws(kc),
            c.ws(kmean),
            c.ws(p.vti),
            c.ws(p.vsc),
            c.ws(kcvar),
            Arg::I32(p.ntb as i32),
            Arg::I32(p.npad as i32),
        ],
    );
    run(
        c.stream,
        &SOL,
        "sol_pooled_quant",
        grid(p.npad, bh),
        [HD as u32, 1, 1],
        &[
            c.ws(kc),
            c.ws(kmean),
            c.ws(p.kci),
            c.ws(p.kcs),
            Arg::I32(p.ntb as i32),
            Arg::I32(p.npad as i32),
        ],
    );
    run(
        c.stream,
        &SOL,
        "sol_prep_q",
        grid(p.nq, bh),
        [HD as u32, 1, 1],
        &[
            Arg::Ptr(q),
            c.ws(kcvar),
            c.ws(p.qi),
            c.ws(p.qs),
            c.ws(p.thr),
            c.ws(p.cen8),
            c.ws(p.cens),
            c.ws(p.qmean),
            Arg::Ptr(blen),
            Arg::I32(c.t as i32),
            Arg::I32(c.h as i32),
            Arg::I32(p.nq as i32),
            Arg::F32(tau),
            Arg::F32(scale_log2),
            Arg::I64(qs[0]),
            Arg::I64(qs[1]),
            Arg::I64(qs[2]),
            Arg::Ptr(ord),
            Arg::I32(c.f16),
        ],
    );
    run(
        c.stream,
        &SOL,
        "sol_prep_k",
        grid(p.ntb, bh),
        [HD as u32, 1, 1],
        &[
            Arg::Ptr(k),
            c.ws(kmean),
            c.ws(p.ki),
            c.ws(p.ksb),
            Arg::Ptr(key_bias),
            Arg::Ptr(blen),
            Arg::I32(c.tk as i32),
            Arg::I32(p.tp as i32),
            Arg::I32(c.h as i32),
            Arg::I64(ks[0]),
            Arg::I64(ks[1]),
            Arg::I64(ks[2]),
            Arg::Ptr(ord),
            Arg::I32(c.f16),
        ],
    );
    run(
        c.stream,
        &SOL,
        "sol_vtranspose",
        grid(p.ntb, bh),
        [HD as u32, 1, 1],
        &[
            Arg::Ptr(v),
            c.ws(p.vsc),
            c.ws(p.vti),
            Arg::I32(c.tk as i32),
            Arg::I32(p.tp as i32),
            Arg::I32(c.h as i32),
            Arg::I64(vs[0]),
            Arg::I64(vs[1]),
            Arg::I64(vs[2]),
            Arg::Ptr(ord),
            Arg::I32(c.f16),
        ],
    );
}

/// Sink ranges and routing options of `run_route_exact`.
struct RouteOpts {
    tail: i32,
    sink: [i32; 4],
    q_offset: i32,
    scale_log2: f32,
    topk_count: i32,
}

/// Summary (tail 2) -> top-k scores and threshold (topk_count >= 0) -> route -> exact (CUDA
/// `run_route_exact`).
unsafe fn route_exact(
    c: &Call,
    out: *mut c_void,
    os: Strides,
    blen: *const c_void,
    ord: *const c_void,
    r: &RouteOpts,
) {
    let p = &c.p;
    let bh = c.bh();
    if !(0..=2).contains(&r.tail) {
        panic!("sol_attn: tail must be 0, 1 or 2, got {}", r.tail);
    }
    if !ord.is_null() && (!blen.is_null() || c.tk != c.t) {
        panic!("sol_attn: a row order takes no token_aug, block_len or longer k");
    }
    let summary = r.tail == 2;
    if summary && ord.is_null() {
        panic!("sol_attn: the per-row tail (tail 2) needs a row order");
    }
    let [_, _, _, anchor] = p.scratch_parts(bh);
    if summary {
        run(
            c.stream,
            &SOL,
            "sol_anchor",
            grid(bh, 1),
            [HD as u32, 1, 1],
            &[
                c.ws(p.qmean),
                c.ws(anchor),
                Arg::I32(c.t as i32),
                Arg::I32(p.nq as i32),
            ],
        );
        run(
            c.stream,
            &SOL,
            "sol_summary",
            grid(p.npad, bh),
            [HD as u32, 1, 1],
            &[
                c.ws(p.ki),
                c.ws(p.ksb),
                c.ws(p.vti),
                c.ws(anchor),
                c.ws(p.ski),
                c.ws(p.sksb),
                c.ws(p.svt),
                Arg::I32(c.t as i32),
                Arg::I32(p.tp as i32),
                Arg::I32(p.ntb as i32),
                Arg::I32(p.npad as i32),
                Arg::F32(r.scale_log2),
            ],
        );
    }
    // Always-exact band relative to the query block: the key blocks holding its own tokens and
    // the 64 tokens on either side; under a row order only its own block.
    let (diag_lo, diag_span) = if ord.is_null() {
        (
            r.q_offset / BLK as i32 - 1,
            2 + i32::from(r.q_offset % BLK as i32 != 0),
        )
    } else {
        (0, 0)
    };
    let route = |thr_ptr: Arg, bits: *mut c_void, scores_only: i32| {
        run(
            c.stream,
            &SOL_256,
            "sol_route",
            grid(p.nq.div_ceil(8), bh),
            [16, 1, 1],
            &[
                c.ws(p.cen8),
                c.ws(p.cens),
                c.ws(p.kci),
                c.ws(p.kcs),
                c.ws(p.vct),
                c.ws(p.vsc),
                thr_ptr,
                c.ws(p.idx),
                c.ws(p.cnt),
                c.ws(p.o_part),
                c.ws(p.m_part),
                c.ws(p.l_part),
                Arg::Ptr(bits),
                Arg::Ptr(blen),
                Arg::I32(r.tail),
                Arg::I32(c.tk as i32),
                Arg::I32(p.ntb as i32),
                Arg::I32(p.npad as i32),
                Arg::I32(p.nq as i32),
                Arg::I32(r.sink[0]),
                Arg::I32(r.sink[1]),
                Arg::I32(r.sink[2]),
                Arg::I32(r.sink[3]),
                Arg::I32(diag_lo),
                Arg::I32(diag_span),
                Arg::F32(r.scale_log2),
                Arg::I32(scores_only),
            ],
        );
    };
    if r.topk_count >= 0 {
        route(c.ws(p.thr), std::ptr::null_mut(), 1);
        run(
            c.stream,
            &SOL,
            "sol_topk_threshold",
            grid(p.nq, bh),
            [256, 1, 1],
            &[
                c.ws(p.idx),
                c.ws(p.thr),
                Arg::I32(p.ntb as i32),
                Arg::I32(p.nq as i32),
                Arg::I32(r.topk_count),
                Arg::I32(r.sink[0]),
                Arg::I32(r.sink[1]),
            ],
        );
    }
    let bits = if summary {
        (c.w as *mut u8).wrapping_add(p.tok_bits).cast()
    } else {
        std::ptr::null_mut()
    };
    route(c.ws(p.thr), bits, 0);
    let null = std::ptr::null::<c_void>();
    let sum_arg = |off: usize| if summary { c.ws(off) } else { Arg::Ptr(null) };
    run(
        c.stream,
        &SOL_256,
        "sol_exact",
        grid(p.nq, bh),
        [128, 1, 1],
        &[
            c.ws(p.qi),
            c.ws(p.qs),
            c.ws(p.ki),
            c.ws(p.ksb),
            c.ws(p.vti),
            c.ws(p.vsc),
            c.ws(p.idx),
            c.ws(p.cnt),
            c.ws(p.o_part),
            c.ws(p.m_part),
            c.ws(p.l_part),
            Arg::Ptr(out),
            Arg::I64(os[0]),
            Arg::I64(os[1]),
            Arg::I64(os[2]),
            Arg::I32(c.t as i32),
            Arg::I32(p.tp as i32),
            Arg::I32(c.h as i32),
            Arg::I32(p.ntb as i32),
            Arg::I32(p.nq as i32),
            Arg::F32(r.scale_log2),
            Arg::I32(c.f16),
            Arg::Ptr(ord),
            sum_arg(p.ski),
            sum_arg(p.sksb),
            sum_arg(p.svt),
            sum_arg(p.tok_bits),
            Arg::I32(p.npad as i32),
        ],
    );
}

/// Sol-Attn and Spark-Attn route and attend with 16-wide INT8 / BF16 DPAS. On a device without it
/// (Arc Alchemist, integrated GPUs) the launchers run exact attention over the same strided
/// tensors instead, which is what the sparse policies approximate. That covers the dispatcher's
/// calls (scale 1/sqrt(128), no key bias, block lengths, row order or query offset); any other
/// call panics. Returns false on a device with 16-wide DPAS.
#[allow(clippy::too_many_arguments)]
unsafe fn exact_without_xmx16(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    [batch, seq_len, key_len, num_heads, elem]: [i32; 5],
    scale: f32,
    defaults: bool,
    [qs, ks, vs, os]: [[i64; 3]; 4],
    stream: *mut c_void,
) -> bool {
    if runtime::stream_supports_xmx16(stream) {
        return false;
    }
    let exact_scale = 1.0 / (HD as f32).sqrt();
    if !defaults || (scale - exact_scale).abs() > exact_scale * 1e-6 {
        panic!("sol_attn: these options need 16-wide DPAS, which this device lacks");
    }
    let u = |x: i64| x as usize;
    crate::xpu::attention::ck_int8_sdpa_strided(
        q,
        u(qs[0]),
        u(qs[1]),
        u(qs[2]),
        k,
        u(ks[0]),
        u(ks[1]),
        u(ks[2]),
        v,
        u(vs[0]),
        u(vs[1]),
        u(vs[2]),
        out,
        u(os[0]),
        u(os[1]),
        u(os[2]),
        std::ptr::null_mut(),
        batch as usize,
        seq_len as usize,
        key_len as usize,
        num_heads as usize,
        num_heads as usize,
        HD,
        if elem == 1 { super::F16 } else { super::BF16 },
        stream,
    );
    true
}

/// Sol-Attn over strided `[B, T, H, 128]` BF16 (`elem` != 1) or FP16 (`elem` == 1) q / k / v into
/// a strided output; CUDA's `launch_sol_attn_strided`. `workspace` holds
/// `sol_attn_workspace_bytes(batch, seq_len, key_len, num_heads, 0).0` bytes.
///
/// # Safety
/// Pointers must be device memory on `stream`'s device covering the given shapes and strides.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_sol_attn_strided(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    batch: i32,
    seq_len: i32,
    key_len: i32,
    num_heads: i32,
    head_dim: i32,
    elem: i32,
    tau: f32,
    scale: f32,
    key_bias: *const c_void,
    blen: *const c_void,
    tail: i32,
    sink_start: i32,
    sink_end: i32,
    sink_q_start: i32,
    sink_q_end: i32,
    q_offset: i32,
    qs_b: i64,
    qs_t: i64,
    qs_h: i64,
    ks_b: i64,
    ks_t: i64,
    ks_h: i64,
    vs_b: i64,
    vs_t: i64,
    vs_h: i64,
    os_b: i64,
    os_t: i64,
    os_h: i64,
    n_tok: i32,
    stream: *mut c_void,
    order: *const c_void,
    topk_count: i32,
) {
    if head_dim != HD as i32 {
        panic!("sol_attn supports head_dim 128, got {head_dim}");
    }
    validate_shape(batch, seq_len, key_len, num_heads);
    if exact_without_xmx16(
        q,
        k,
        v,
        out,
        [batch, seq_len, key_len, num_heads, elem],
        scale,
        key_bias.is_null() && blen.is_null() && order.is_null() && q_offset == 0 && n_tok == 0,
        [
            [qs_b, qs_t, qs_h],
            [ks_b, ks_t, ks_h],
            [vs_b, vs_t, vs_h],
            [os_b, os_t, os_h],
        ],
        stream,
    ) {
        return;
    }
    if n_tok != 0 {
        panic!("sol_attn: token routing (token_aug > 0) has no XPU implementation, got {n_tok}");
    }
    let (b, t, tk, h) = (
        batch as usize,
        seq_len as usize,
        key_len as usize,
        num_heads as usize,
    );
    let c = Call {
        b,
        t,
        tk,
        h,
        f16: i32::from(elem == 1),
        p: Plan::new(b, t, tk, h),
        w: workspace,
        stream,
    };
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    preprocess(
        &c,
        q,
        [qs_b, qs_t, qs_h],
        k,
        [ks_b, ks_t, ks_h],
        v,
        [vs_b, vs_t, vs_h],
        key_bias,
        blen,
        order,
        tau,
        scale_log2,
    );
    route_exact(
        &c,
        out,
        [os_b, os_t, os_h],
        blen,
        order,
        &RouteOpts {
            tail,
            sink: [sink_start, sink_end, sink_q_start, sink_q_end],
            q_offset,
            scale_log2,
            topk_count,
        },
    );
}

/// `launch_sol_attn_strided` into a contiguous `[B, T, H, 128]` output (CUDA `launch_sol_attn`).
///
/// # Safety
/// See `launch_sol_attn_strided`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_sol_attn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    batch: i32,
    seq_len: i32,
    key_len: i32,
    num_heads: i32,
    head_dim: i32,
    elem: i32,
    tau: f32,
    scale: f32,
    key_bias: *const c_void,
    blen: *const c_void,
    tail: i32,
    sink_start: i32,
    sink_end: i32,
    sink_q_start: i32,
    sink_q_end: i32,
    q_offset: i32,
    qs_b: i64,
    qs_t: i64,
    qs_h: i64,
    ks_b: i64,
    ks_t: i64,
    ks_h: i64,
    vs_b: i64,
    vs_t: i64,
    vs_h: i64,
    n_tok: i32,
    stream: *mut c_void,
    order: *const c_void,
    topk_count: i32,
) {
    let row = num_heads as i64 * HD as i64;
    launch_sol_attn_strided(
        q,
        k,
        v,
        out,
        workspace,
        batch,
        seq_len,
        key_len,
        num_heads,
        head_dim,
        elem,
        tau,
        scale,
        key_bias,
        blen,
        tail,
        sink_start,
        sink_end,
        sink_q_start,
        sink_q_end,
        q_offset,
        qs_b,
        qs_t,
        qs_h,
        ks_b,
        ks_t,
        ks_h,
        vs_b,
        vs_t,
        vs_h,
        seq_len as i64 * row,
        row,
        HD as i64,
        n_tok,
        stream,
        order,
        topk_count,
    );
}

/// Spark-Reblock's per-head row order into the workspace's `ord` slot: identity when reblocking
/// is off or there are at most 64 non-sink tokens, else the features, coarse median splits down
/// to 1024-row windows, and the leaf grouping.
#[allow(clippy::too_many_arguments)]
unsafe fn spark_reblock(
    c: &Call,
    sp: &SparkPlan,
    q: *const c_void,
    qs: Strides,
    k: *const c_void,
    ks: Strides,
    sink_tok: usize,
    enable_reblock: bool,
) {
    let bh = c.bh();
    let t = c.t;
    let finalize = |perm: Arg| {
        run(
            c.stream,
            &SOL,
            "spark_finalize_ord",
            grid(t.div_ceil(256), bh),
            [256, 1, 1],
            &[
                perm,
                c.ws(sp.ord),
                Arg::I32(sink_tok as i32),
                Arg::I32(t as i32),
                Arg::I32(sp.total_1024 as i32),
            ],
        );
    };
    if !enable_reblock || sp.n_nonsink <= BLK {
        finalize(Arg::Ptr(std::ptr::null()));
        return;
    }
    let qk = [
        Arg::I64(qs[0]),
        Arg::I64(qs[1]),
        Arg::I64(qs[2]),
        Arg::I64(ks[0]),
        Arg::I64(ks[1]),
        Arg::I64(ks[2]),
        Arg::I32(c.f16),
    ];
    let head = [Arg::Ptr(q), Arg::Ptr(k), c.ws(sp.qk_mean)];
    let mut args = head.to_vec();
    args.extend([
        Arg::I32(c.h as i32),
        Arg::I32(sink_tok as i32),
        Arg::I32(t as i32),
    ]);
    args.extend(qk);
    run(
        c.stream,
        &SOL,
        "spark_qk_mean",
        grid(bh, 1),
        [256, 1, 1],
        &args,
    );
    let mut args = head.to_vec();
    args.extend([
        c.ws(sp.q_dirs),
        Arg::I32(c.h as i32),
        Arg::I32(sink_tok as i32),
        Arg::I32(t as i32),
    ]);
    args.extend(qk);
    run(
        c.stream,
        &SOL,
        "spark_dirs",
        grid(16, bh),
        [HD as u32, 1, 1],
        &args,
    );
    let mut args = head.to_vec();
    args.extend([
        c.ws(sp.q_dirs),
        c.ws(sp.feat),
        c.ws(sp.perm_a),
        Arg::I32(c.h as i32),
        Arg::I32(sink_tok as i32),
        Arg::I32(sp.n_nonsink as i32),
        Arg::I32(sp.total_1024 as i32),
    ]);
    args.extend(qk);
    run(
        c.stream,
        &SOL,
        "spark_features",
        grid(sp.total_1024 / 64 + 1, bh),
        [128, 1, 1],
        &args,
    );
    let mut w0 = 1024usize;
    while w0 < sp.n_nonsink {
        w0 <<= 1;
    }
    let (mut cur, mut alt) = (sp.perm_a, sp.perm_b);
    let mut win = w0;
    while win > 1024 {
        run(
            c.stream,
            &SOL,
            "spark_split",
            grid(sp.n_nonsink.div_ceil(win), bh),
            [256, 1, 1],
            &[
                c.ws(sp.feat),
                c.ws(cur),
                c.ws(alt),
                c.ws(sp.bins),
                Arg::I32(sp.n_nonsink as i32),
                Arg::I32(win as i32),
                Arg::I32(sp.total_1024 as i32),
            ],
        );
        std::mem::swap(&mut cur, &mut alt);
        win >>= 1;
    }
    run(
        c.stream,
        &SOL,
        "spark_group_leaves",
        grid(sp.total_1024 / 1024, bh),
        [512, 1, 1],
        &[
            c.ws(sp.feat),
            c.ws(cur),
            Arg::I32(sp.n_nonsink as i32),
            Arg::I32(1024),
            Arg::I32(sp.total_1024 as i32),
        ],
    );
    finalize(c.ws(cur));
}

/// Spark-Attn (Spark-Reblock row order + Spark-Reweight summary tail over Sol-Attn) over strided
/// `[B, T, H, 128]` BF16 / FP16 tensors; CUDA's `launch_spark_attn_strided`. `workspace` holds
/// `spark_attn_workspace_bytes(batch, seq_len, num_heads)` bytes.
///
/// # Safety
/// Pointers must be device memory on `stream`'s device covering the given shapes and strides.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_spark_attn_strided(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    batch: i32,
    seq_len: i32,
    num_heads: i32,
    head_dim: i32,
    elem: i32,
    tau: f32,
    scale: f32,
    sink_blocks: i32,
    topk_count: i32,
    enable_reblock: i32,
    enable_reweight: i32,
    qs_b: i64,
    qs_t: i64,
    qs_h: i64,
    ks_b: i64,
    ks_t: i64,
    ks_h: i64,
    vs_b: i64,
    vs_t: i64,
    vs_h: i64,
    os_b: i64,
    os_t: i64,
    os_h: i64,
    stream: *mut c_void,
) {
    if head_dim != HD as i32 {
        panic!("spark_attn supports head_dim 128, got {head_dim}");
    }
    validate_shape(batch, seq_len, seq_len, num_heads);
    if exact_without_xmx16(
        q,
        k,
        v,
        out,
        [batch, seq_len, seq_len, num_heads, elem],
        scale,
        true,
        [
            [qs_b, qs_t, qs_h],
            [ks_b, ks_t, ks_h],
            [vs_b, vs_t, vs_h],
            [os_b, os_t, os_h],
        ],
        stream,
    ) {
        return;
    }
    let (b, t, h) = (batch as usize, seq_len as usize, num_heads as usize);
    let ntb = t.div_ceil(BLK) as i32;
    let clamped_sink = sink_blocks.clamp(0, ntb);
    let sink_tok = (clamped_sink as usize * BLK).min(t);
    let sp = SparkPlan::new(b, t, h, sink_tok);
    let c = Call {
        b,
        t,
        tk: t,
        h,
        f16: i32::from(elem == 1),
        p: Plan::new(b, t, t, h),
        w: workspace,
        stream,
    };
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let (qs, ks, vs, os) = (
        [qs_b, qs_t, qs_h],
        [ks_b, ks_t, ks_h],
        [vs_b, vs_t, vs_h],
        [os_b, os_t, os_h],
    );
    let ord: *const c_void = if enable_reblock == 0 && enable_reweight == 0 {
        std::ptr::null()
    } else {
        spark_reblock(&c, &sp, q, qs, k, ks, sink_tok, enable_reblock != 0);
        (workspace as *const u8).wrapping_add(sp.ord).cast()
    };
    let tail = if !ord.is_null() && enable_reweight != 0 {
        2
    } else {
        1
    };
    let null = std::ptr::null();
    preprocess(&c, q, qs, k, ks, v, vs, null, null, ord, tau, scale_log2);
    route_exact(
        &c,
        out,
        os,
        null,
        ord,
        &RouteOpts {
            tail,
            sink: [0, clamped_sink, 0, clamped_sink],
            q_offset: 0,
            scale_log2,
            topk_count,
        },
    );
}

#[cfg(test)]
mod tests {
    //! Each stage against a host port of the CUDA stage (fed the device's own inputs to that
    //! stage), the launchers against the whole host pipeline, and the cosine against exact FP64
    //! attention.

    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, f16_val, signed, DevBuf, Gpu};

    const NEG: f32 = -3.0e38;
    const LOG2E: f32 = std::f32::consts::LOG2_E;

    /// f32 -> FP16 bits, round to nearest even (finite inputs).
    fn f16_rne(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let a = x & 0x7fff_ffff;
        if a >= 0x477f_f000 {
            return sign | 0x7c00;
        }
        if a < 0x3880_0000 {
            // below 2^-14: a multiple of 2^-24
            let m = (f32::from_bits(a) as f64 * 16_777_216.0).round_ties_even() as u16;
            return sign | m;
        }
        let e = ((a >> 23) as i32 - 127 + 15) as u32;
        let mant = a & 0x7f_ffff;
        let mut h = (e << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
            h += 1;
        }
        sign | h as u16
    }

    fn round_elem(v: f32, f16: bool) -> f32 {
        if f16 {
            f16_val(f16_rne(v))
        } else {
            bf16_val(bf16_bits(v))
        }
    }

    fn bits_elem(v: f32, f16: bool) -> u16 {
        if f16 {
            f16_rne(v)
        } else {
            bf16_bits(v)
        }
    }

    fn q8(x: f32, inv: f32) -> i8 {
        (x * inv).round_ties_even().clamp(-127.0, 127.0) as i8
    }

    fn block_len(blen: Option<&[i32]>, n: usize, t: usize) -> usize {
        let rem = BLK.min(t - n * BLK);
        match blen {
            Some(bl) => rem.min(bl[n].max(1) as usize),
            None => rem,
        }
    }

    /// Byte offset of (key, channel) in a packed K tile (sol.cl `sol_kpk`).
    fn kpk(key: usize, c: usize) -> usize {
        ((((key >> 4) * 4 + (c >> 5)) * 8 + ((c >> 2) & 7)) * 16 + (key & 15)) * 4 + (c & 3)
    }

    /// Byte offset of (channel, key) in a packed V^T tile (sol.cl `sol_vpk`).
    fn vpk(c: usize, key: usize) -> usize {
        let x = (key & 32) | ((key & 15) << 1) | ((key >> 4) & 1);
        ((((x >> 5) * 8 + (c >> 4)) * 8 + ((x >> 2) & 7)) * 16 + (c & 15)) * 4 + (x & 3)
    }

    fn rd_f32(ws: &[u8], off: usize, i: usize) -> f32 {
        f32::from_le_bytes(ws[off + 4 * i..off + 4 * i + 4].try_into().unwrap())
    }
    fn rd_u32(ws: &[u8], off: usize, i: usize) -> u32 {
        u32::from_le_bytes(ws[off + 4 * i..off + 4 * i + 4].try_into().unwrap())
    }
    fn rd_u16(ws: &[u8], off: usize, i: usize) -> u16 {
        u16::from_le_bytes(ws[off + 2 * i..off + 2 * i + 2].try_into().unwrap())
    }

    #[derive(Clone, Copy)]
    struct Dims {
        b: usize,
        t: usize,
        tk: usize,
        h: usize,
    }

    impl Dims {
        fn bh(&self) -> usize {
            self.b * self.h
        }
        fn plan(&self) -> Plan {
            Plan::new(self.b, self.t, self.tk, self.h)
        }
    }

    /// Logical [B, S, H, 128] q (S = t) and k, v (S = tk), already rounded to the element type.
    struct Qkv {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }

    /// Tokens in `groups` clusters per head: q and k are `amp` times the cluster's unit direction
    /// plus noise and v leans towards a per-cluster mean, so a query keeps most of its softmax
    /// mass on its cluster. `block_aligned`: each 64-token block is one cluster (clusters
    /// scattered over the sequence); otherwise tokens of the clusters interleave pseudo-randomly.
    fn clustered(
        d: &Dims,
        groups: usize,
        amp: f32,
        block_aligned: bool,
        seed: u32,
        f16: bool,
    ) -> Qkv {
        let dirs = signed(d.bh() * groups * 2 * HD, seed, 1.0);
        let noise = signed((d.t + 2 * d.tk) * d.bh() * HD, seed ^ 0x5bd1, 1.0);
        let unit = |i: usize| {
            let v = &dirs[i * HD..(i + 1) * HD];
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / n).collect::<Vec<f32>>()
        };
        let mut rng = seed.wrapping_mul(747_796_405).wrapping_add(1);
        let mut assign = |tok: usize, bh: usize| -> usize {
            if block_aligned {
                ((tok / BLK) * 7 + bh * 3) % groups
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                (rng >> 8) as usize % groups
            }
        };
        let mut q = vec![0f32; d.b * d.t * d.h * HD];
        let mut k = vec![0f32; d.b * d.tk * d.h * HD];
        let mut v = vec![0f32; d.b * d.tk * d.h * HD];
        let mut ni = 0;
        for bi in 0..d.b {
            for hi in 0..d.h {
                let bh = bi * d.h + hi;
                let dir: Vec<Vec<f32>> = (0..groups).map(|g| unit((bh * groups + g) * 2)).collect();
                let vdir: Vec<Vec<f32>> = (0..groups)
                    .map(|g| unit((bh * groups + g) * 2 + 1))
                    .collect();
                for s in 0..d.tk.max(d.t) {
                    let g = assign(s, bh);
                    for c in 0..HD {
                        if s < d.t {
                            q[((bi * d.t + s) * d.h + hi) * HD + c] =
                                round_elem(amp * dir[g][c] + 0.35 * noise[ni], f16);
                            ni += 1;
                        }
                        if s < d.tk {
                            k[((bi * d.tk + s) * d.h + hi) * HD + c] =
                                round_elem(amp * dir[g][c] + 0.35 * noise[ni] + 0.2, f16);
                            v[((bi * d.tk + s) * d.h + hi) * HD + c] =
                                round_elem(4.0 * vdir[g][c] + 0.8 * noise[ni + 1], f16);
                            ni += 2;
                        }
                    }
                }
            }
        }
        Qkv { q, k, v }
    }

    /// q, k and v interleaved per token, [B, S, 3, H, 128], with the element strides of each.
    struct DevQkv {
        buf: DevBuf<u16>,
        qs: Strides,
        ks: Strides,
        k_off: usize,
        v_off: usize,
    }

    fn upload_qkv(gpu: &Gpu, x: &Qkv, d: &Dims, f16: bool) -> DevQkv {
        let s = d.t.max(d.tk);
        let row = 3 * d.h * HD;
        let mut host = vec![0u16; d.b * s * row];
        for bi in 0..d.b {
            for si in 0..s {
                for hi in 0..d.h {
                    for c in 0..HD {
                        let base = (bi * s + si) * row + hi * HD + c;
                        if si < d.t {
                            host[base] = bits_elem(x.q[((bi * d.t + si) * d.h + hi) * HD + c], f16);
                        }
                        if si < d.tk {
                            let i = ((bi * d.tk + si) * d.h + hi) * HD + c;
                            host[base + d.h * HD] = bits_elem(x.k[i], f16);
                            host[base + 2 * d.h * HD] = bits_elem(x.v[i], f16);
                        }
                    }
                }
            }
        }
        let st = [(s * row) as i64, row as i64, HD as i64];
        DevQkv {
            buf: gpu.upload(&host),
            qs: st,
            ks: st,
            k_off: d.h * HD,
            v_off: 2 * d.h * HD,
        }
    }

    impl DevQkv {
        fn q(&self) -> *const c_void {
            self.buf.ptr()
        }
        fn k(&self) -> *const c_void {
            (self.buf.ptr() as *const u16)
                .wrapping_add(self.k_off)
                .cast()
        }
        fn v(&self) -> *const c_void {
            (self.buf.ptr() as *const u16)
                .wrapping_add(self.v_off)
                .cast()
        }
    }

    /// Output padded to 136 channels per head, so the head stride differs from 128.
    const OPAD: usize = 136;

    fn read_out(gpu: &Gpu, buf: &DevBuf<u16>, d: &Dims, f16: bool) -> Vec<f32> {
        let raw = gpu.download(buf);
        let mut out = vec![0f32; d.b * d.t * d.h * HD];
        for bi in 0..d.b {
            for s in 0..d.t {
                for hi in 0..d.h {
                    for c in 0..HD {
                        let h = raw[((bi * d.t + s) * d.h + hi) * OPAD + c];
                        out[((bi * d.t + s) * d.h + hi) * HD + c] =
                            if f16 { f16_val(h) } else { bf16_val(h) };
                    }
                }
            }
        }
        out
    }

    // -----------------------------------------------------------------------------------------
    // Carriers
    // -----------------------------------------------------------------------------------------

    /// The preprocess / vtranspose outputs in natural layouts: qi [B,T,H,128], qs [B,T,H],
    /// ki and vt [B*H, Tp, 128] (vt key-major), ksb [B*H, Tp], kci [B*H, NPAD, 128], kcs, vct
    /// [B*H, 128, NPAD] bf16 bits, thr / cens [B*H, NQ], cen8 / qmean [B*H, NQ, 128], vsc.
    #[derive(Clone)]
    struct Carriers {
        qi: Vec<i8>,
        qs: Vec<f32>,
        ki: Vec<i8>,
        ksb: Vec<[f32; 2]>,
        vt: Vec<i8>,
        vsc: Vec<f32>,
        kci: Vec<i8>,
        kcs: Vec<f32>,
        vct: Vec<u16>,
        thr: Vec<f32>,
        cen8: Vec<i8>,
        cens: Vec<f32>,
        qmean: Vec<f32>,
    }

    fn read_carriers(ws: &[u8], d: &Dims) -> Carriers {
        let p = d.plan();
        let bh = d.bh();
        let (tp, npad, nq) = (p.tp, p.npad, p.nq);
        let mut ki = vec![0i8; bh * tp * HD];
        let mut vt = vec![0i8; bh * tp * HD];
        let mut ksb = vec![[0f32; 2]; bh * tp];
        for b in 0..bh {
            for key in 0..tp {
                let (n, j) = (key / BLK, key % BLK);
                for c in 0..HD {
                    ki[(b * tp + key) * HD + c] =
                        ws[p.ki + (b * tp + n * BLK) * HD + kpk(j, c)] as i8;
                    vt[(b * tp + key) * HD + c] =
                        ws[p.vti + b * HD * tp + n * BLK * HD + vpk(c, j)] as i8;
                }
                ksb[b * tp + key] = [
                    rd_f32(ws, p.ksb, 2 * (b * tp + key)),
                    rd_f32(ws, p.ksb, 2 * (b * tp + key) + 1),
                ];
            }
        }
        let mut kci = vec![0i8; bh * npad * HD];
        for b in 0..bh {
            for n in 0..npad {
                for c in 0..HD {
                    kci[(b * npad + n) * HD + c] =
                        ws[p.kci + (b * npad + (n & !63)) * HD + kpk(n & 63, c)] as i8;
                }
            }
        }
        let ntok = d.b * d.t * d.h;
        Carriers {
            qi: ws[p.qi..p.qi + ntok * HD]
                .iter()
                .map(|&x| x as i8)
                .collect(),
            qs: (0..ntok).map(|i| rd_f32(ws, p.qs, i)).collect(),
            ki,
            ksb,
            vt,
            vsc: (0..bh * HD).map(|i| rd_f32(ws, p.vsc, i)).collect(),
            kci,
            kcs: (0..bh * npad).map(|i| rd_f32(ws, p.kcs, i)).collect(),
            vct: (0..bh * HD * npad).map(|i| rd_u16(ws, p.vct, i)).collect(),
            thr: (0..bh * nq).map(|i| rd_f32(ws, p.thr, i)).collect(),
            cen8: ws[p.cen8..p.cen8 + bh * nq * HD]
                .iter()
                .map(|&x| x as i8)
                .collect(),
            cens: (0..bh * nq).map(|i| rd_f32(ws, p.cens, i)).collect(),
            qmean: (0..bh * nq * HD).map(|i| rd_f32(ws, p.qmean, i)).collect(),
        }
    }

    /// Preprocess options (the launcher's key_bias, blen and row order).
    #[derive(Clone, Default)]
    struct Prep {
        ord: Option<Vec<i32>>,
        blen: Option<Vec<i32>>,
        kbias: Option<Vec<f32>>,
        tau: f32,
        scale_log2: f32,
    }

    /// Host port of sol_attn_preprocess.cu + sol_attn_vtranspose.cu.
    fn host_preprocess(x: &Qkv, d: &Dims, cfg: &Prep) -> Carriers {
        let p = d.plan();
        let (bh_n, tp, npad, nq, ntb) = (d.bh(), p.tp, p.npad, p.nq, p.ntb);
        let blen = cfg.blen.as_deref();
        let mut out = Carriers {
            qi: vec![0; d.b * d.t * d.h * HD],
            qs: vec![0.0; d.b * d.t * d.h],
            ki: vec![0; bh_n * tp * HD],
            ksb: vec![[0.0; 2]; bh_n * tp],
            vt: vec![0; bh_n * tp * HD],
            vsc: vec![0.0; bh_n * HD],
            kci: vec![0; bh_n * npad * HD],
            kcs: vec![0.0; bh_n * npad],
            vct: vec![0; bh_n * HD * npad],
            thr: vec![0.0; bh_n * nq],
            cen8: vec![0; bh_n * nq * HD],
            cens: vec![0.0; bh_n * nq],
            qmean: vec![0.0; bh_n * nq * HD],
        };
        for bi in 0..d.b {
            for hi in 0..d.h {
                let bh = bi * d.h + hi;
                let src = |pos: usize, len_t: usize| -> usize {
                    match &cfg.ord {
                        Some(o) => o[bh * len_t + pos] as usize,
                        None => pos,
                    }
                };
                let kv =
                    |a: &Vec<f32>, row: usize, c: usize| a[((bi * d.tk + row) * d.h + hi) * HD + c];
                // pass 1-3
                let mut kc = vec![0f32; ntb * HD];
                let mut vamax = [0f32; HD];
                for n in 0..ntb {
                    let len = block_len(blen, n, d.tk);
                    for c in 0..HD {
                        let (mut sk, mut sv) = (0f32, 0f32);
                        for i in 0..len {
                            let row = src(n * BLK + i, d.tk);
                            sk += kv(&x.k, row, c);
                            let vv = kv(&x.v, row, c);
                            sv += vv;
                            vamax[c] = vamax[c].max(vv.abs());
                        }
                        kc[n * HD + c] = sk / len as f32;
                        out.vct[(bh * HD + c) * npad + n] = bf16_bits(sv);
                    }
                }
                let mut kmean = [0f32; HD];
                let mut kcvar = [0f32; HD];
                for c in 0..HD {
                    let (mut sm, mut ss) = (0f32, 0f32);
                    for n in 0..ntb {
                        let v = kc[n * HD + c];
                        sm += v;
                        ss = v.mul_add(v, ss);
                    }
                    let m = sm / ntb as f32;
                    kmean[c] = m;
                    kcvar[c] = (ss / ntb as f32 - m * m).max(0.0);
                    out.vsc[bh * HD + c] = (vamax[c] / 127.0).max(1e-8);
                }
                for n in 0..ntb {
                    let xs: Vec<f32> = (0..HD).map(|c| kc[n * HD + c] - kmean[c]).collect();
                    let sc = (xs.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0).max(1e-12);
                    out.kcs[bh * npad + n] = sc;
                    for c in 0..HD {
                        out.kci[(bh * npad + n) * HD + c] = q8(xs[c], 1.0 / sc);
                    }
                }
                // pass 4: q
                for qb in 0..nq {
                    let t0 = qb * BLK;
                    let len = block_len(blen, qb, d.t);
                    let nrows = BLK.min(d.t - t0);
                    let tile: Vec<f32> = (0..BLK * HD)
                        .map(|i| {
                            let (tt, c) = (i / HD, i % HD);
                            if tt < len {
                                x.q[((bi * d.t + src(t0 + tt, d.t)) * d.h + hi) * HD + c]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    for tt in 0..nrows {
                        let row = &tile[tt * HD..(tt + 1) * HD];
                        let a = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let live = tt < len;
                        let sc = if live { (a / 127.0).max(1e-8) } else { 0.0 };
                        let inv = if live { 1.0 / sc } else { 0.0 };
                        let tok = (bi * d.t + t0 + tt) * d.h + hi;
                        out.qs[tok] = sc;
                        for c in 0..HD {
                            out.qi[tok * HD + c] = q8(row[c], inv);
                        }
                    }
                    let mut cen = [0f32; HD];
                    for c in 0..HD {
                        let mut s = 0f32;
                        for tt in 0..len {
                            s += tile[tt * HD + c];
                        }
                        cen[c] = s / len as f32;
                    }
                    let csc = (cen.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-8);
                    let qr = bh * nq + qb;
                    let mut var = 0f64;
                    for c in 0..HD {
                        out.cen8[qr * HD + c] = q8(cen[c], 1.0 / csc);
                        out.qmean[qr * HD + c] = cen[c];
                        var += (cen[c] * cen[c] * kcvar[c]) as f64;
                    }
                    out.cens[qr] = csc;
                    let var = var as f32;
                    out.thr[qr] = cfg.tau * (var * cfg.scale_log2 * cfg.scale_log2 + 1e-6).sqrt();
                }
                // pass 5: k
                for n in 0..ntb {
                    let t0 = n * BLK;
                    let len = block_len(blen, n, d.tk);
                    for pk in 0..BLK {
                        let live = pk < len;
                        let xs: Vec<f32> = (0..HD)
                            .map(|c| if live { kv(&x.k, src(t0 + pk, d.tk), c) } else { 0.0 } - kmean[c])
                            .collect();
                        let sc = (xs.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-8);
                        let bias = match (&cfg.kbias, live) {
                            (Some(kb), true) => kb[bi * d.tk + t0 + pk],
                            _ => 0.0,
                        };
                        let key = bh * tp + t0 + pk;
                        out.ksb[key] = [if live { sc } else { 0.0 }, if live { bias } else { NEG }];
                        for c in 0..HD {
                            out.ki[key * HD + c] = if live { q8(xs[c], 1.0 / sc) } else { 0 };
                        }
                    }
                }
                // vtranspose
                for tok in 0..tp {
                    for c in 0..HD {
                        out.vt[(bh * tp + tok) * HD + c] = if tok < d.tk {
                            q8(kv(&x.v, src(tok, d.tk), c), 1.0 / out.vsc[bh * HD + c])
                        } else {
                            0
                        };
                    }
                }
            }
        }
        out
    }

    #[track_caller]
    fn assert_carriers(what: &str, got: &Carriers, want: &Carriers) {
        let eq_i8 = |name: &str, a: &[i8], b: &[i8]| {
            let bad = a.iter().zip(b).filter(|(x, y)| x != y).count();
            assert_eq!(bad, 0, "{what}: {name}: {bad} of {} bytes differ", a.len());
        };
        let eq_f32 = |name: &str, a: &[f32], b: &[f32]| {
            let bad = a
                .iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(bad, 0, "{what}: {name}: {bad} of {} values differ", a.len());
        };
        eq_i8("qi", &got.qi, &want.qi);
        eq_f32("qs", &got.qs, &want.qs);
        eq_i8("ki", &got.ki, &want.ki);
        let flat = |v: &[[f32; 2]]| v.iter().flatten().copied().collect::<Vec<f32>>();
        eq_f32("ksb", &flat(&got.ksb), &flat(&want.ksb));
        eq_i8("vt", &got.vt, &want.vt);
        eq_f32("vsc", &got.vsc, &want.vsc);
        eq_i8("kci", &got.kci, &want.kci);
        eq_f32("kcs", &got.kcs, &want.kcs);
        assert_eq!(got.vct, want.vct, "{what}: vct");
        eq_i8("cen8", &got.cen8, &want.cen8);
        eq_f32("cens", &got.cens, &want.cens);
        eq_f32("qmean", &got.qmean, &want.qmean);
        for (i, (a, b)) in got.thr.iter().zip(&want.thr).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * b.abs() + 1e-6,
                "{what}: thr[{i}] {a} vs {b}"
            );
        }
    }

    // -----------------------------------------------------------------------------------------
    // Route
    // -----------------------------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct RouteCfg {
        tail: i32,
        sink: [i32; 4],
        diag_lo: i32,
        diag_span: i32,
        scale_log2: f32,
        summary: bool,
    }

    /// Route's outputs: routed lists, the tail state (o as f32 of the stored bf16) and the
    /// unrouted-block bits.
    struct RouteOut {
        lists: Vec<Vec<u16>>,
        o: Vec<f32>,
        m: Vec<f32>,
        l: Vec<f32>,
        bits: Vec<u32>,
    }

    fn read_route(ws: &[u8], d: &Dims) -> RouteOut {
        let p = d.plan();
        let rows = d.bh() * p.nq;
        let w = p.ntb.div_ceil(32);
        RouteOut {
            lists: (0..rows)
                .map(|r| {
                    let n = rd_u32(ws, p.cnt, r) as usize;
                    (0..n).map(|i| rd_u16(ws, p.idx, r * p.ntb + i)).collect()
                })
                .collect(),
            o: (0..rows * HD)
                .map(|i| bf16_val(rd_u16(ws, p.o_part, i)))
                .collect(),
            m: (0..rows).map(|i| rd_f32(ws, p.m_part, i)).collect(),
            l: (0..rows).map(|i| rd_f32(ws, p.l_part, i)).collect(),
            bits: (0..rows * w).map(|i| rd_u32(ws, p.tok_bits, i)).collect(),
        }
    }

    fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }

    /// The pooled score of centroid (bh, qb) against pooled block n, as both route passes compute it.
    fn pooled_score(
        c: &Carriers,
        d: &Dims,
        bh: usize,
        qb: usize,
        n: usize,
        scale_log2: f32,
    ) -> f32 {
        let p = d.plan();
        let qr = bh * p.nq + qb;
        let acc = dot_i8(
            &c.cen8[qr * HD..(qr + 1) * HD],
            &c.kci[(bh * p.npad + n) * HD..(bh * p.npad + n + 1) * HD],
        );
        acc as f32 * (c.cens[qr] * scale_log2) * c.kcs[bh * p.npad + n]
    }

    fn f16_code(score: f32) -> u32 {
        let u = f16_rne(score) as u32;
        if u & 0x8000 != 0 {
            !u & 0xffff
        } else {
            u | 0x8000
        }
    }

    fn f16_of_code(c: u32) -> f32 {
        f16_val(if c & 0x8000 != 0 {
            (c ^ 0x8000) as u16
        } else {
            (!c & 0xffff) as u16
        })
    }

    /// Top-k thresholds (sol_topk_threshold_kernel) from the FP16 pooled scores.
    fn host_topk_thr(c: &Carriers, d: &Dims, k: i32, sink: [i32; 2], scale_log2: f32) -> Vec<f32> {
        let p = d.plan();
        let mut thr = vec![0f32; d.bh() * p.nq];
        for bh in 0..d.bh() {
            for qb in 0..p.nq {
                if k <= 0 {
                    thr[bh * p.nq + qb] = 3.0e38;
                    continue;
                }
                let mut codes: Vec<u32> = (0..p.ntb)
                    .filter(|&b| !(b as i32 >= sink[0] && (b as i32) < sink[1]))
                    .map(|b| f16_code(pooled_score(c, d, bh, qb, b, scale_log2)))
                    .collect();
                codes.sort_unstable_by(|a, b| b.cmp(a));
                let cc = codes[k as usize - 1];
                thr[bh * p.nq + qb] = 0.5 * (f16_of_code(cc) + f16_of_code(cc.saturating_sub(1)));
            }
        }
        thr
    }

    /// Host port of sol_route_kernel over the given carriers and thresholds.
    fn host_route(
        c: &Carriers,
        d: &Dims,
        cfg: &RouteCfg,
        thr: &[f32],
        blen: Option<&[i32]>,
    ) -> RouteOut {
        let p = d.plan();
        let (nq, ntb, npad) = (p.nq, p.ntb, p.npad);
        let w = ntb.div_ceil(32);
        let rows = d.bh() * nq;
        let mut out = RouteOut {
            lists: vec![Vec::new(); rows],
            o: vec![0.0; rows * HD],
            m: vec![0.0; rows],
            l: vec![0.0; rows],
            bits: vec![0; rows * w],
        };
        let [ss, se, sqs, sqe] = cfg.sink;
        for bh in 0..d.bh() {
            for qb in 0..nq {
                let qr = bh * nq + qb;
                let qsink = (qb as i32) >= sqs && (qb as i32) < sqe;
                let mut list: Vec<u16> =
                    (ss.max(0)..se.min(ntb as i32)).map(|b| b as u16).collect();
                let (mut m, mut l) = (NEG, 0f32);
                let mut o = [0f32; HD];
                for gs in (0..ntb).step_by(BLK) {
                    let mut pv = [NEG; BLK];
                    let mut lenb = [0f32; BLK];
                    for j in 0..BLK {
                        let b = gs + j;
                        if b >= ntb {
                            continue;
                        }
                        lenb[j] = block_len(blen, b, d.tk) as f32;
                        let pre = (b as i32) >= ss && (b as i32) < se;
                        let score = pooled_score(c, d, bh, qb, b, cfg.scale_log2);
                        let routed = score >= thr[qr]
                            || ((b as i32 - qb as i32 - cfg.diag_lo) as u32)
                                <= cfg.diag_span as u32;
                        let cand = !pre && (qsink || routed);
                        if cand {
                            list.push(b as u16);
                        }
                        let ctok = cfg.summary && !pre && !cand;
                        if ctok {
                            out.bits[qr * w + b / 32] |= 1 << (b % 32);
                        }
                        if cfg.tail != 0 && !(pre || cand || ctok) {
                            pv[j] = score;
                        }
                    }
                    let m_new = pv.iter().fold(m, |a, &v| a.max(v));
                    let alpha = (m - m_new).exp2();
                    m = m_new;
                    let pr: Vec<f32> = pv
                        .iter()
                        .map(|&v| if v <= NEG { 0.0 } else { (v - m_new).exp2() })
                        .collect();
                    l = l * alpha + pr.iter().zip(&lenb).map(|(a, b)| a * b).sum::<f32>();
                    if cfg.tail == 1 {
                        for (ch, oc) in o.iter_mut().enumerate() {
                            let mut acc = *oc * alpha;
                            for j in 0..BLK.min(ntb - gs) {
                                acc += bf16_val(bf16_bits(pr[j]))
                                    * bf16_val(c.vct[(bh * HD + ch) * npad + gs + j]);
                            }
                            *oc = acc;
                        }
                    }
                }
                out.lists[qr] = list;
                out.m[qr] = m;
                out.l[qr] = l * 255.0;
                for ch in 0..HD {
                    out.o[qr * HD + ch] =
                        bf16_val(bf16_bits(o[ch] * (255.0 / c.vsc[bh * HD + ch])));
                }
            }
        }
        out
    }

    #[track_caller]
    fn assert_route(what: &str, got: &RouteOut, want: &RouteOut, summary: bool) {
        for (r, (a, b)) in got.lists.iter().zip(&want.lists).enumerate() {
            assert_eq!(a, b, "{what}: routed list of row {r}");
        }
        // Route writes the unrouted-block bits only for the Spark-Reweight summary.
        if summary {
            assert_eq!(got.bits, want.bits, "{what}: unrouted-block bits");
        }
        for r in 0..got.m.len() {
            assert!(
                got.m[r] == want.m[r] || (got.m[r] - want.m[r]).abs() <= 1e-5 * want.m[r].abs(),
                "{what}: m[{r}] {} vs {}",
                got.m[r],
                want.m[r]
            );
            assert!(
                (got.l[r] - want.l[r]).abs() <= 1e-4 * want.l[r].abs() + 1e-6,
                "{what}: l[{r}] {} vs {}",
                got.l[r],
                want.l[r]
            );
            let row = |v: &[f32]| v[r * HD..(r + 1) * HD].to_vec();
            let (a, b) = (row(&got.o), row(&want.o));
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            for ch in 0..HD {
                assert!(
                    (a[ch] - b[ch]).abs() <= 2e-2 * scale,
                    "{what}: o[{r}][{ch}] {} vs {}",
                    a[ch],
                    b[ch]
                );
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // Summary tail
    // -----------------------------------------------------------------------------------------

    /// Summary keys [B*H, NPAD, 128], their (scale, log2 mass) and values [B*H, NPAD, 128].
    struct Summary {
        k: Vec<i8>,
        sb: Vec<[f32; 2]>,
        v: Vec<i8>,
    }

    fn read_summary(ws: &[u8], d: &Dims) -> Summary {
        let p = d.plan();
        let (bh_n, npad) = (d.bh(), p.npad);
        let mut k = vec![0i8; bh_n * npad * HD];
        let mut v = vec![0i8; bh_n * npad * HD];
        for bh in 0..bh_n {
            for n in 0..npad {
                for c in 0..HD {
                    k[(bh * npad + n) * HD + c] =
                        ws[p.ski + (bh * npad + (n & !63)) * HD + kpk(n & 63, c)] as i8;
                    v[(bh * npad + n) * HD + c] =
                        ws[p.svt + bh * HD * npad + (n >> 6) * BLK * HD + vpk(c, n & 63)] as i8;
                }
            }
        }
        Summary {
            k,
            sb: (0..bh_n * npad)
                .map(|i| [rd_f32(ws, p.sksb, 2 * i), rd_f32(ws, p.sksb, 2 * i + 1)])
                .collect(),
            v,
        }
    }

    /// Host port of prep_anchor + prep_summary.
    fn host_summary(c: &Carriers, d: &Dims, scale_log2: f32) -> Summary {
        let p = d.plan();
        let (bh_n, npad, ntb, nq, tp) = (d.bh(), p.npad, p.ntb, p.nq, p.tp);
        let mut s = Summary {
            k: vec![0; bh_n * npad * HD],
            sb: vec![[0.0, NEG]; bh_n * npad],
            v: vec![0; bh_n * npad * HD],
        };
        for bh in 0..bh_n {
            let mut a = [0f32; HD];
            for (ch, av) in a.iter_mut().enumerate() {
                let mut sum = 0f32;
                for n in 0..nq {
                    sum = c.qmean[(bh * nq + n) * HD + ch]
                        .mul_add(BLK.min(d.t - n * BLK) as f32, sum);
                }
                *av = sum / d.t as f32;
            }
            for n in 0..ntb {
                let len = BLK.min(d.tk - n * BLK);
                let key = |j: usize| {
                    &c.ki[(bh * tp + n * BLK + j) * HD..(bh * tp + n * BLK + j + 1) * HD]
                };
                let ksc = |j: usize| c.ksb[bh * tp + n * BLK + j][0];
                let sw: Vec<f32> = (0..BLK)
                    .map(|j| {
                        let dot: f32 = (0..HD).map(|ch| a[ch] * key(j)[ch] as f32).sum();
                        dot * ksc(j) * scale_log2
                    })
                    .collect();
                let m = sw[..len].iter().fold(NEG, |x, &y| x.max(y));
                let w: Vec<f32> = (0..BLK)
                    .map(|j| if j < len { (sw[j] - m).exp2() } else { 0.0 })
                    .collect();
                let den: f32 = w.iter().sum();
                let mut sk = [0f32; HD];
                let mut sv = [0f32; HD];
                for ch in 0..HD {
                    for j in 0..BLK {
                        sk[ch] = (w[j] * ksc(j)).mul_add(key(j)[ch] as f32, sk[ch]);
                        sv[ch] =
                            w[j].mul_add(c.vt[(bh * tp + n * BLK + j) * HD + ch] as f32, sv[ch]);
                    }
                    sk[ch] /= den;
                    sv[ch] /= den;
                }
                let adot: f32 = (0..HD).map(|ch| a[ch] * sk[ch]).sum();
                let sc = (sk.iter().fold(0f32, |x, v| x.max(v.abs())) / 127.0).max(1e-12);
                for ch in 0..HD {
                    s.k[(bh * npad + n) * HD + ch] = q8(sk[ch], 1.0 / sc);
                    s.v[(bh * npad + n) * HD + ch] = q8(sv[ch], 1.0);
                }
                s.sb[bh * npad + n] = [sc, m + den.log2() - adot * scale_log2];
            }
        }
        s
    }

    #[track_caller]
    fn assert_summary(what: &str, got: &Summary, want: &Summary) {
        // the anchor dot products sum in another order, so a byte may land one step over
        let near = |name: &str, a: &[i8], b: &[i8]| {
            let mut off = 0;
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                let dd = (*x as i32 - *y as i32).abs();
                assert!(dd <= 1, "{what}: summary {name}[{i}] {x} vs {y}");
                off += usize::from(dd != 0);
            }
            assert!(
                off * 100 <= a.len(),
                "{what}: summary {name}: {off} of {} bytes one step off",
                a.len()
            );
        };
        near("k", &got.k, &want.k);
        near("v", &got.v, &want.v);
        for (i, (a, b)) in got.sb.iter().zip(&want.sb).enumerate() {
            assert!(
                (a[0] - b[0]).abs() <= 1e-3 * b[0].abs() + 1e-12,
                "{what}: summary scale[{i}] {a:?} vs {b:?}"
            );
            assert!(
                a[1] == b[1] || (a[1] - b[1]).abs() <= 1e-3 * b[1].abs().max(1.0),
                "{what}: summary mass[{i}] {a:?} vs {b:?}"
            );
        }
    }

    // -----------------------------------------------------------------------------------------
    // Exact
    // -----------------------------------------------------------------------------------------

    /// One query row's softmax state in the exact stage; `c` is the scale o and l are carried in.
    struct RowState {
        o: Vec<f32>,
        m: f32,
        c: f32,
        l: f32,
    }

    /// One 64-key tile of the exact stage (sol.cl `sol_tile`) for one row: keys and values
    /// [64, 128] key-major, (scale, bias) per key.
    fn tile_step(
        st: &mut RowState,
        qrow: &[i8],
        qsc: f32,
        keys: &[i8],
        kb: &[[f32; 2]],
        vals: &[i8],
    ) {
        let s: Vec<f32> = (0..BLK)
            .map(|j| {
                (dot_i8(qrow, &keys[j * HD..(j + 1) * HD]) as f32).mul_add(qsc * kb[j][0], kb[j][1])
            })
            .collect();
        let bmax = s.iter().fold(st.m - 20.0, |a, &v| a.max(v));
        let alpha = (st.c - bmax).exp2();
        st.c = bmax;
        st.m = st.m.max(bmax);
        let m_off = bmax - 7.994_353_4;
        let pu: Vec<i32> = s
            .iter()
            .map(|&v| (v - m_off).exp2().round_ties_even().clamp(0.0, 255.0) as i32)
            .collect();
        st.l = st.l * alpha + pu.iter().sum::<i32>() as f32;
        for (ch, oc) in st.o.iter_mut().enumerate() {
            let dsum: i32 = (0..BLK).map(|j| pu[j] * vals[j * HD + ch] as i32).sum();
            *oc = oc.mul_add(alpha, dsum as f32);
        }
    }

    /// Host port of sol_exact_kernel: from the carriers, route's lists and handover state and
    /// the summary tail; output [B, T, H, 128] rounded to the element type.
    #[allow(clippy::too_many_arguments)]
    fn host_exact(
        c: &Carriers,
        rt: &RouteOut,
        sum: Option<&Summary>,
        d: &Dims,
        ord: Option<&[i32]>,
        scale_log2: f32,
        f16: bool,
    ) -> Vec<f32> {
        let p = d.plan();
        let (nq, ntb, tp, npad) = (p.nq, p.ntb, p.tp, p.npad);
        let w = ntb.div_ceil(32);
        let mut out = vec![0f32; d.b * d.t * d.h * HD];
        for bi in 0..d.b {
            for hi in 0..d.h {
                let bh = bi * d.h + hi;
                for qb in 0..nq {
                    let qr = bh * nq + qb;
                    for r in qb * BLK..(qb * BLK + BLK).min(d.t) {
                        let tok = (bi * d.t + r) * d.h + hi;
                        let qrow = &c.qi[tok * HD..(tok + 1) * HD];
                        let qsc = c.qs[tok] * scale_log2;
                        let mut st = RowState {
                            o: rt.o[qr * HD..(qr + 1) * HD].to_vec(),
                            m: rt.m[qr],
                            c: rt.m[qr],
                            l: rt.l[qr],
                        };
                        for &blk in &rt.lists[qr] {
                            let k0 = bh * tp + blk as usize * BLK;
                            let r = k0..k0 + BLK;
                            let rh = k0 * HD..(k0 + BLK) * HD;
                            tile_step(&mut st, qrow, qsc, &c.ki[rh.clone()], &c.ksb[r], &c.vt[rh]);
                        }
                        if let (Some(s), Some(_)) = (sum, ord) {
                            for base in (0..ntb).step_by(BLK) {
                                let bit = |j: usize| {
                                    let n = base + j;
                                    n < ntb && (rt.bits[qr * w + n / 32] >> (n % 32)) & 1 == 1
                                };
                                if !(0..BLK).any(bit) {
                                    continue;
                                }
                                let k0 = bh * npad + base;
                                let kb: Vec<[f32; 2]> = (0..BLK)
                                    .map(|j| if bit(j) { s.sb[k0 + j] } else { [0.0, NEG] })
                                    .collect();
                                let rh = k0 * HD..(k0 + BLK) * HD;
                                tile_step(&mut st, qrow, qsc, &s.k[rh.clone()], &kb, &s.v[rh]);
                            }
                        }
                        let (o, l) = (st.o, st.l);
                        let inv = 1.0 / l.max(1e-30);
                        let orow = ord.map_or(r, |o| o[bh * d.t + r] as usize);
                        for ch in 0..HD {
                            out[((bi * d.t + orow) * d.h + hi) * HD + ch] =
                                round_elem(o[ch] * inv * c.vsc[bh * HD + ch], f16);
                        }
                    }
                }
            }
        }
        out
    }

    /// Largest error relative to the output's RMS, and the cosine.
    fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
        let (mut dot, mut ga, mut wa, mut maxe) = (0f64, 0f64, 0f64, 0f64);
        for (&g, &w) in got.iter().zip(want) {
            let (g, w) = (g as f64, w as f64);
            dot += g * w;
            ga += g * g;
            wa += w * w;
            maxe = maxe.max((g - w).abs());
        }
        let rms = (wa / want.len() as f64).sqrt();
        (
            maxe / rms.max(1e-30),
            dot / (ga.sqrt() * wa.sqrt()).max(1e-30),
        )
    }

    /// softmax(q k^T scale + bias ln 2) v in FP64 for every head of the given query tokens; keys
    /// past a block's valid length are dead. Returns [rows, H, 128].
    fn exact_attention(
        x: &Qkv,
        d: &Dims,
        rows: &[(usize, usize)],
        scale: f32,
        prep: &Prep,
    ) -> Vec<f64> {
        let blen = prep.blen.as_deref();
        let mut out = Vec::with_capacity(rows.len() * d.h * HD);
        for &(bi, r) in rows {
            for hi in 0..d.h {
                let qrow = &x.q[((bi * d.t + r) * d.h + hi) * HD..][..HD];
                let mut s = Vec::with_capacity(d.tk);
                for j in 0..d.tk {
                    let live = j % BLK < block_len(blen, j / BLK, d.tk);
                    if !live {
                        s.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let krow = &x.k[((bi * d.tk + j) * d.h + hi) * HD..][..HD];
                    let dot: f64 = qrow
                        .iter()
                        .zip(krow)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum();
                    let bias = prep
                        .kbias
                        .as_ref()
                        .map_or(0.0, |kb| kb[bi * d.tk + j] as f64);
                    s.push(dot * scale as f64 + bias * std::f64::consts::LN_2);
                }
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = s.iter().map(|&v| (v - mx).exp()).collect();
                let den: f64 = p.iter().sum();
                for ch in 0..HD {
                    let mut acc = 0f64;
                    for j in 0..d.tk {
                        if p[j] != 0.0 {
                            acc += p[j] * x.v[((bi * d.tk + j) * d.h + hi) * HD + ch] as f64;
                        }
                    }
                    out.push(acc / den);
                }
            }
        }
        out
    }

    fn pick_rows(out: &[f32], d: &Dims, rows: &[(usize, usize)]) -> Vec<f32> {
        let mut v = Vec::new();
        for &(bi, r) in rows {
            v.extend_from_slice(&out[(bi * d.t + r) * d.h * HD..(bi * d.t + r + 1) * d.h * HD]);
        }
        v
    }

    /// Cosine of the device output against exact FP64 attention on every 5th query row.
    fn cosine_vs_exact(x: &Qkv, d: &Dims, got: &[f32], scale: f32, prep: &Prep) -> f64 {
        let rows: Vec<(usize, usize)> = (0..d.b)
            .flat_map(|bi| {
                (0..d.t)
                    .filter(move |r| (r + bi) % 5 == 0)
                    .map(move |r| (bi, r))
            })
            .collect();
        let want: Vec<f32> = exact_attention(x, d, &rows, scale, prep)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        compare(&pick_rows(got, d, &rows), &want).1
    }

    /// The top-k block count the dispatcher asks for at `permille` of the non-sink key blocks.
    fn topk_count(ntb: usize, sink_blocks: usize, permille: u32) -> i32 {
        let rem = ntb.saturating_sub(sink_blocks);
        if rem == 0 {
            0
        } else {
            ((rem as f32 * permille as f32 * 0.001).round() as i32).max(1)
        }
    }

    /// Checks one finished launch: every stage against its host port fed the device's inputs to
    /// that stage, then the output against the whole host pipeline; returns the output's cosine
    /// against exact FP64 attention.
    #[allow(clippy::too_many_arguments)]
    fn check_run(
        what: &str,
        x: &Qkv,
        d: &Dims,
        ws: &[u8],
        got: &[f32],
        prep: &Prep,
        rc: &RouteCfg,
        topk: i32,
        f16: bool,
        scale: f32,
    ) -> f64 {
        let ord = prep.ord.as_deref();
        let blen = prep.blen.as_deref();
        let dev = read_carriers(ws, d);
        let host = host_preprocess(x, d, prep);
        // with top-k the thr slot holds the top-k thresholds instead of tau's
        let mut dev_tau = dev.clone();
        if topk >= 0 {
            dev_tau.thr = host.thr.clone();
        }
        assert_carriers(what, &dev_tau, &host);
        let thr = if topk >= 0 {
            let t = host_topk_thr(&dev, d, topk, [rc.sink[0], rc.sink[1]], rc.scale_log2);
            assert_eq!(dev.thr, t, "{what}: top-k thresholds");
            t
        } else {
            dev.thr.clone()
        };
        let dev_rt = read_route(ws, d);
        let host_rt = host_route(&dev, d, rc, &thr, blen);
        assert_route(what, &dev_rt, &host_rt, rc.summary);
        let (dev_sum, host_sum) = if rc.summary {
            let ds = read_summary(ws, d);
            let hs = host_summary(&dev, d, rc.scale_log2);
            assert_summary(what, &ds, &hs);
            (Some(ds), Some(hs))
        } else {
            (None, None)
        };
        // exact stage from the device's own carriers, lists and handover state
        let want = host_exact(&dev, &dev_rt, dev_sum.as_ref(), d, ord, rc.scale_log2, f16);
        let (err, cos) = compare(got, &want);
        assert!(
            err < 0.05 && cos > 0.99999,
            "{what}: exact stage vs host port: max err / rms {err}, cosine {cos}"
        );
        // the whole host pipeline
        let pipe = host_exact(
            &host,
            &host_rt,
            host_sum.as_ref(),
            d,
            ord,
            rc.scale_log2,
            f16,
        );
        let (err_p, cos_p) = compare(got, &pipe);
        assert!(
            err_p < 0.1 && cos_p > 0.9999,
            "{what}: vs host pipeline: max err / rms {err_p}, cosine {cos_p}"
        );
        let cos_exact = cosine_vs_exact(x, d, got, scale, prep);
        let routed: usize = dev_rt.lists.iter().map(|l| l.len()).sum();
        println!(
            "{what}: routed {:.1}% of key blocks; vs host exact stage max err/rms {err:.2e}; vs host pipeline \
             cosine {cos_p:.7}; vs FP64 exact attention cosine {cos_exact:.5}",
            100.0 * routed as f64 / (dev_rt.lists.len() * d.plan().ntb) as f64
        );
        cos_exact
    }

    struct SolCase {
        name: &'static str,
        f16: bool,
        t: usize,
        tk: usize,
        sink_blocks: i32,
        topk_permille: u32,
        q_offset: i32,
        key_bias: bool,
        blen: bool,
        tail: i32,
    }

    #[test]
    fn test_xpu_sol_stages_and_launcher_match_host_ports() {
        let Some(gpu) = Gpu::open() else { return };
        // These check the INT8 / sparse intermediates; without 16-wide DPAS the launchers run
        // exact attention instead.
        if !unsafe { super::runtime::stream_supports_xmx16(gpu.stream()) } {
            return;
        }
        let cases = [
            SolCase {
                name: "sol bf16 tau",
                f16: false,
                t: 1000,
                tk: 1000,
                sink_blocks: 1,
                topk_permille: 0,
                q_offset: 0,
                key_bias: false,
                blen: false,
                tail: 1,
            },
            SolCase {
                name: "sol fp16 top-25%",
                f16: true,
                t: 1000,
                tk: 1000,
                sink_blocks: 2,
                topk_permille: 250,
                q_offset: 0,
                key_bias: false,
                blen: false,
                tail: 1,
            },
            SolCase {
                name: "sol bf16 top-25% longer keys, key bias, block lengths",
                f16: false,
                t: 900,
                tk: 1100,
                sink_blocks: 1,
                topk_permille: 250,
                q_offset: 200,
                key_bias: true,
                blen: true,
                tail: 1,
            },
            SolCase {
                name: "sol fp16 tau, no tail",
                f16: true,
                t: 777,
                tk: 777,
                sink_blocks: 0,
                topk_permille: 0,
                q_offset: 0,
                key_bias: false,
                blen: false,
                tail: 0,
            },
        ];
        for (ci, cs) in cases.iter().enumerate() {
            let d = Dims {
                b: 2,
                t: cs.t,
                tk: cs.tk,
                h: 3,
            };
            let p = d.plan();
            let x = clustered(&d, 8, 6.0, true, 11 + ci as u32, cs.f16);
            let dq = upload_qkv(&gpu, &x, &d, cs.f16);
            let scale = 1.0 / (HD as f32).sqrt();
            let tau = 0.8f32;
            let kbias: Option<Vec<f32>> = cs.key_bias.then(|| {
                signed(d.b * d.tk, 77, 1.0)
                    .iter()
                    .map(|v| v * 2.0)
                    .collect()
            });
            let blen: Option<Vec<i32>> = cs.blen.then(|| {
                (0..p.ntb)
                    .map(|n| if n % 3 == 1 { 40 + (n % 7) as i32 } else { 64 })
                    .collect()
            });
            let kb_dev = kbias.as_ref().map(|v| gpu.upload(v));
            let bl_dev = blen.as_ref().map(|v| gpu.upload(v));
            let (bytes, _) = sol_attn_workspace_bytes(d.b, d.t, d.tk, d.h, 0);
            let ws = gpu.alloc::<u8>(bytes);
            let out = gpu.alloc::<u16>(d.b * d.t * d.h * OPAD);
            let topk = if cs.topk_permille > 0 {
                topk_count(p.ntb, cs.sink_blocks as usize, cs.topk_permille)
            } else {
                -1
            };
            let os = [(d.t * d.h * OPAD) as i64, (d.h * OPAD) as i64, OPAD as i64];
            unsafe {
                launch_sol_attn_strided(
                    dq.q(),
                    dq.k(),
                    dq.v(),
                    out.ptr_mut(),
                    ws.ptr_mut(),
                    d.b as i32,
                    d.t as i32,
                    d.tk as i32,
                    d.h as i32,
                    HD as i32,
                    if cs.f16 { 1 } else { 2 },
                    tau,
                    scale,
                    kb_dev.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                    bl_dev.as_ref().map_or(std::ptr::null(), |b| b.ptr()),
                    cs.tail,
                    0,
                    cs.sink_blocks,
                    0,
                    cs.sink_blocks,
                    cs.q_offset,
                    dq.qs[0],
                    dq.qs[1],
                    dq.qs[2],
                    dq.ks[0],
                    dq.ks[1],
                    dq.ks[2],
                    dq.ks[0],
                    dq.ks[1],
                    dq.ks[2],
                    os[0],
                    os[1],
                    os[2],
                    0,
                    gpu.stream(),
                    std::ptr::null(),
                    topk,
                );
            }
            let got = read_out(&gpu, &out, &d, cs.f16);
            let wsb = gpu.download(&ws);
            let prep = Prep {
                ord: None,
                blen,
                kbias,
                tau,
                scale_log2: scale * LOG2E,
            };
            let rc = RouteCfg {
                tail: cs.tail,
                sink: [0, cs.sink_blocks, 0, cs.sink_blocks],
                diag_lo: cs.q_offset / 64 - 1,
                diag_span: 2 + i32::from(cs.q_offset % 64 != 0),
                scale_log2: scale * LOG2E,
                summary: false,
            };
            let cos = check_run(cs.name, &x, &d, &wsb, &got, &prep, &rc, topk, cs.f16, scale);
            if cs.tail == 1 && !cs.key_bias {
                assert!(
                    cos > 0.98,
                    "{}: cosine {cos} against exact attention",
                    cs.name
                );
            }
        }
    }

    #[test]
    fn test_xpu_sol_packed_entry_matches_strided_entry() {
        let Some(gpu) = Gpu::open() else { return };
        let d = Dims {
            b: 2,
            t: 700,
            tk: 700,
            h: 2,
        };
        let x = clustered(&d, 6, 6.0, true, 5, false);
        let dq = upload_qkv(&gpu, &x, &d, false);
        let (bytes, _) = sol_attn_workspace_bytes(d.b, d.t, d.tk, d.h, 0);
        let ws = gpu.alloc::<u8>(bytes);
        let packed = gpu.alloc::<u16>(d.b * d.t * d.h * HD);
        let strided = gpu.alloc::<u16>(d.b * d.t * d.h * OPAD);
        let scale = 1.0 / (HD as f32).sqrt();
        unsafe {
            launch_sol_attn(
                dq.q(),
                dq.k(),
                dq.v(),
                packed.ptr_mut(),
                ws.ptr_mut(),
                2,
                700,
                700,
                2,
                128,
                2,
                0.5,
                scale,
                std::ptr::null(),
                std::ptr::null(),
                1,
                0,
                1,
                0,
                1,
                0,
                dq.qs[0],
                dq.qs[1],
                dq.qs[2],
                dq.ks[0],
                dq.ks[1],
                dq.ks[2],
                dq.ks[0],
                dq.ks[1],
                dq.ks[2],
                0,
                gpu.stream(),
                std::ptr::null(),
                3,
            );
            launch_sol_attn_strided(
                dq.q(),
                dq.k(),
                dq.v(),
                strided.ptr_mut(),
                ws.ptr_mut(),
                2,
                700,
                700,
                2,
                128,
                2,
                0.5,
                scale,
                std::ptr::null(),
                std::ptr::null(),
                1,
                0,
                1,
                0,
                1,
                0,
                dq.qs[0],
                dq.qs[1],
                dq.qs[2],
                dq.ks[0],
                dq.ks[1],
                dq.ks[2],
                dq.ks[0],
                dq.ks[1],
                dq.ks[2],
                (d.t * d.h * OPAD) as i64,
                (d.h * OPAD) as i64,
                OPAD as i64,
                0,
                gpu.stream(),
                std::ptr::null(),
                3,
            );
        }
        let a = gpu.download(&packed);
        let b = gpu.download(&strided);
        for i in 0..d.b * d.t * d.h {
            assert_eq!(
                &a[i * HD..(i + 1) * HD],
                &b[i * OPAD..i * OPAD + HD],
                "row {i}"
            );
        }
    }

    // -----------------------------------------------------------------------------------------
    // Spark-Reblock
    // -----------------------------------------------------------------------------------------

    /// The 16-lane xor-butterfly sum every lane of the sub-group ends with.
    fn butterfly16(x: &[f32; 16]) -> f32 {
        let mut v = *x;
        for o in [1, 2, 4, 8] {
            let prev = v;
            for l in 0..16 {
                v[l] = prev[l] + prev[l ^ o];
            }
        }
        v[0]
    }

    /// sol.cl `spark_power16` on a 16 x 16 matrix (row d = lane d).
    fn power16(cv: &[[f32; 16]; 16], iters: usize) -> [f32; 16] {
        let mut v = [0f32; 16];
        for d in 0..16 {
            for e in 0..16 {
                v[d] += cv[d][e];
            }
        }
        for _ in 0..iters {
            let mut nv = [0f32; 16];
            for d in 0..16 {
                for e in 0..16 {
                    nv[d] = cv[d][e].mul_add(v[e], nv[d]);
                }
            }
            let sq: [f32; 16] = std::array::from_fn(|d| nv[d] * nv[d]);
            let nrm = butterfly16(&sq);
            for d in 0..16 {
                v[d] = nv[d] / nrm.max(1e-30).sqrt();
            }
        }
        v
    }

    /// Host port of spark_qk_mean, spark_dirs and spark_features: per head the means [2, 128],
    /// the directions [16, 128] and the features [n + 1, 16] (f32 of the BF16 the kernel stores).
    fn host_features(x: &Qkv, d: &Dims, sink_tok: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = d.t - sink_tok;
        let bh_n = d.bh();
        let mut means = vec![0f32; bh_n * 2 * HD];
        let mut dirs = vec![0f32; bh_n * 16 * HD];
        let mut feat = vec![0f32; bh_n * (n + 1) * 16];
        for bi in 0..d.b {
            for hi in 0..d.h {
                let bh = bi * d.h + hi;
                let qv = |t: usize, c: usize| x.q[((bi * d.t + t) * d.h + hi) * HD + c];
                let kv = |t: usize, c: usize| x.k[((bi * d.t + t) * d.h + hi) * HD + c];
                let step = if n > 1024 { n / 1024 } else { 1 };
                let chunks = 16.min(n.div_ceil(64));
                let inv_n = 1.0 / n.div_ceil(step) as f32;
                for c in 0..HD {
                    let (mut aq, mut ak) = (0f32, 0f32);
                    for xch in 0..chunks {
                        let (mut sq, mut sk) = (0f32, 0f32);
                        let mut i = xch * step;
                        while i < n {
                            sq += qv(sink_tok + i, c);
                            sk += kv(sink_tok + i, c);
                            i += chunks * step;
                        }
                        aq += sq * inv_n;
                        ak += sk * inv_n;
                    }
                    means[bh * 2 * HD + c] = aq;
                    means[bh * 2 * HD + HD + c] = ak;
                }
                let (qm, km) = (
                    &means[bh * 2 * HD..][..HD],
                    &means[bh * 2 * HD + HD..][..HD],
                );
                for dir in 0..16 {
                    let seg_len = (n / 16).max(1);
                    let seg_start = (dir * seg_len).min(n.saturating_sub(1));
                    let samples = 32.min(n);
                    let stride = 16.max((n / samples.max(1)) & !15);
                    let acc: Vec<f32> = (0..HD)
                        .map(|c| {
                            let mut a = 0f32;
                            for s in 0..samples {
                                let t = sink_tok + (seg_start + dir + s * stride) % n;
                                let w = if s & 1 == 1 { 0.75f32 } else { 1.25 };
                                a = w.mul_add((kv(t, c) - km[c]) + 0.5 * (qv(t, c) - qm[c]), a);
                            }
                            a
                        })
                        .collect();
                    let nrm2: f32 = acc.iter().map(|a| a * a).sum();
                    for c in 0..HD {
                        dirs[(bh * 16 + dir) * HD + c] = if nrm2 < 1e-18 {
                            if c & 15 == dir {
                                (if ((dir & 7) & (c >> 4)).count_ones() & 1 == 1 {
                                    -1.0
                                } else {
                                    1.0
                                }) * 0.353_553_39
                            } else {
                                0.0
                            }
                        } else {
                            acc[c] / nrm2.max(1e-20).sqrt()
                        };
                    }
                }
                for i in 0..n {
                    let t = sink_tok + i;
                    let dq: Vec<f32> = (0..HD).map(|c| qv(t, c) - qm[c]).collect();
                    let dk: Vec<f32> = (0..HD).map(|c| kv(t, c) - km[c]).collect();
                    let nq: f32 = dq.iter().map(|v| v * v).sum();
                    let nk: f32 = dk.iter().map(|v| v * v).sum();
                    let u: Vec<f32> = (0..HD)
                        .map(|c| dk[c] / nk.max(1e-12).sqrt() + 0.5 * dq[c] / nq.max(1e-12).sqrt())
                        .collect();
                    let pr: Vec<f32> = (0..16)
                        .map(|f| (0..HD).map(|c| u[c] * dirs[(bh * 16 + f) * HD + c]).sum())
                        .collect();
                    let fnrm: f32 = pr.iter().map(|v| v * v).sum();
                    for f in 0..16 {
                        feat[(bh * (n + 1) + i) * 16 + f] =
                            bf16_val(bf16_bits(pr[f] / fnrm.max(1e-24).sqrt()));
                    }
                }
            }
        }
        (means, dirs, feat)
    }

    /// Host port of spark_group_leaves on one node: `ids` (its rows, in position order) sorted by
    /// the four leaf levels. `fr(row)` gives a row's 16 BF16 features.
    fn host_leaves(ids: &[i32], fr: &dyn Fn(usize) -> [f32; 16]) -> Vec<i32> {
        let m = ids.len();
        if m <= BLK || m > 1024 {
            return ids.to_vec();
        }
        let mut sf = vec![[0i32; 16]; 1024];
        for (slot, &id) in ids.iter().enumerate() {
            let f = fr(id as usize);
            for e in 0..16 {
                sf[slot][e] = (f[e].clamp(-1.0, 1.0) * 127.0).round_ties_even() as i32;
            }
        }
        let mut key: Vec<u32> = (0..1024)
            .map(|j| if j < m { j as u32 } else { u32::MAX })
            .collect();
        let mut w = 1024usize;
        while w > BLK {
            let mut dirs = vec![[0f32; 16]; 8];
            for (win, dir) in dirs.iter_mut().enumerate() {
                let a = win * w;
                if a >= m || (m - a).min(w) <= BLK {
                    continue;
                }
                let cnt = (m - a).min(w);
                let mut g = [[0i32; 16]; 16];
                let mut s = [0i32; 16];
                for k in &key[a..a + cnt] {
                    let f = &sf[(k & 1023) as usize];
                    for dd in 0..16 {
                        s[dd] += f[dd];
                        for e in 0..16 {
                            g[dd][e] += f[dd] * f[e];
                        }
                    }
                }
                let mut cv = [[0f32; 16]; 16];
                for dd in 0..16 {
                    let md = s[dd] as f32 / cnt as f32;
                    for e in 0..16 {
                        cv[dd][e] = (g[dd][e] as f32 - md * s[e] as f32) * (1.0 / (127.0 * 127.0));
                    }
                }
                *dir = power16(&cv, 16);
            }
            for p in 0..m {
                let win = p / w;
                let slot = key[p] & 1023;
                let mut dot = 0f32;
                if (m - win * w).min(w) > BLK {
                    for e in 0..16 {
                        dot = (sf[slot as usize][e] as f32).mul_add(dirs[win][e], dot);
                    }
                }
                let q = ((dot * (32000.0 / 127.0)).round_ties_even() as i32 + 32768).clamp(0, 65535)
                    as u32;
                key[p] = (q << 10) | slot;
            }
            for chunk in key.chunks_mut(w) {
                chunk.sort_unstable();
            }
            w >>= 1;
        }
        key[..m].iter().map(|k| ids[(k & 1023) as usize]).collect()
    }

    fn read_bf16_slot(ws: &[u8], off: usize, n: usize) -> Vec<f32> {
        (0..n).map(|i| bf16_val(rd_u16(ws, off, i))).collect()
    }

    #[test]
    fn test_xpu_spark_reblock_stages_match_host_ports() {
        let Some(gpu) = Gpu::open() else { return };
        for (ci, &(f16, t, sink_blocks)) in [(false, 2200usize, 1usize), (true, 1500, 2)]
            .iter()
            .enumerate()
        {
            let what = format!("spark reblock {} T {t}", if f16 { "fp16" } else { "bf16" });
            let d = Dims {
                b: 2,
                t,
                tk: t,
                h: 3,
            };
            let x = clustered(&d, 8, 6.0, false, 31 + ci as u32, f16);
            let dq = upload_qkv(&gpu, &x, &d, f16);
            let sink_tok = sink_blocks * BLK;
            let sp = SparkPlan::new(d.b, t, d.h, sink_tok);
            let ws = gpu.alloc::<u8>(unsafe { spark_attn_workspace_bytes(2, t as i32, 3) });
            let c = Call {
                b: d.b,
                t,
                tk: t,
                h: d.h,
                f16: i32::from(f16),
                p: d.plan(),
                w: ws.ptr_mut(),
                stream: gpu.stream(),
            };
            unsafe { spark_reblock(&c, &sp, dq.q(), dq.qs, dq.k(), dq.ks, sink_tok, true) };
            let wsb = gpu.download(&ws);
            let n = sp.n_nonsink;
            let bh_n = d.bh();
            // means, directions, features
            let (hm, hd, _) = host_features(&x, &d, sink_tok);
            let gm: Vec<f32> = (0..bh_n * 2 * HD)
                .map(|i| rd_f32(&wsb, sp.qk_mean, i))
                .collect();
            let gd: Vec<f32> = (0..bh_n * 16 * HD)
                .map(|i| rd_f32(&wsb, sp.q_dirs, i))
                .collect();
            for i in 0..gm.len() {
                assert!(
                    (gm[i] - hm[i]).abs() <= 1e-4 * hm[i].abs().max(1.0),
                    "{what}: mean[{i}] {} vs {}",
                    gm[i],
                    hm[i]
                );
            }
            for i in 0..gd.len() {
                assert!(
                    (gd[i] - hd[i]).abs() <= 1e-4,
                    "{what}: dir[{i}] {} vs {}",
                    gd[i],
                    hd[i]
                );
            }
            let gf = read_bf16_slot(&wsb, sp.feat, bh_n * (n + 1) * 16);
            let (_, _, hf) = host_features(&x, &d, sink_tok);
            let mut off = 0;
            for i in 0..gf.len() {
                let e = (gf[i] - hf[i]).abs();
                assert!(e <= 1.6e-2, "{what}: feature[{i}] {} vs {}", gf[i], hf[i]);
                off += usize::from(e != 0.0);
            }
            assert!(
                off * 50 <= gf.len(),
                "{what}: {off} of {} features differ",
                gf.len()
            );
            // the row order: a permutation per head, sinks in place
            let ord: Vec<i32> = (0..bh_n * t)
                .map(|i| rd_u32(&wsb, sp.ord, i) as i32)
                .collect();
            for bh in 0..bh_n {
                let o = &ord[bh * t..(bh + 1) * t];
                let mut seen = vec![false; t];
                for (pos, &r) in o.iter().enumerate() {
                    assert!(!seen[r as usize], "{what}: row {r} twice");
                    seen[r as usize] = true;
                    if pos < sink_tok {
                        assert_eq!(r as usize, pos, "{what}: sink row moved");
                    }
                }
            }

            // leaves stage alone: the device's features, identity rows, against the host port
            let total = sp.total_1024;
            let mut perm = vec![0i32; bh_n * total];
            for bh in 0..bh_n {
                for i in 0..total {
                    perm[bh * total + i] = i as i32;
                }
            }
            let perm_dev = gpu.upload(&perm);
            let feat_dev = gpu.upload(
                &(0..bh_n * (n + 1) * 16)
                    .map(|i| rd_u16(&wsb, sp.feat, i))
                    .collect::<Vec<u16>>(),
            );
            run(
                gpu.stream(),
                &SOL,
                "spark_group_leaves",
                grid(total / 1024, bh_n),
                [512, 1, 1],
                &[
                    Arg::Ptr(feat_dev.ptr()),
                    Arg::Ptr(perm_dev.ptr()),
                    Arg::I32(n as i32),
                    Arg::I32(1024),
                    Arg::I32(total as i32),
                ],
            );
            let leaves = gpu.download(&perm_dev);
            let (mut same, mut all) = (0, 0);
            for bh in 0..bh_n {
                let fr = |row: usize| -> [f32; 16] {
                    std::array::from_fn(|e| gf[(bh * (n + 1) + row) * 16 + e])
                };
                for node in 0..total / 1024 {
                    let p0 = node * 1024;
                    if p0 >= n {
                        continue;
                    }
                    let m = (n - p0).min(1024);
                    let ids: Vec<i32> = (p0..p0 + m).map(|i| i as i32).collect();
                    let want = host_leaves(&ids, &fr);
                    let got = &leaves[bh * total + p0..bh * total + p0 + m];
                    let mut sorted = got.to_vec();
                    sorted.sort_unstable();
                    assert_eq!(
                        sorted, ids,
                        "{what}: leaves are not a permutation of the node"
                    );
                    same += got.iter().zip(&want).filter(|(a, b)| a == b).count();
                    all += m;
                }
            }
            assert!(
                same * 100 >= all * 99,
                "{what}: leaf order matches the host port at {same} of {all} positions"
            );

            // one coarse split: the left half holds the rows below the median projection
            let win = 2048usize;
            let n_win = n.div_ceil(win);
            let out_dev = gpu.alloc::<i32>(bh_n * total);
            let bins_dev = gpu.alloc::<u16>(bh_n * total);
            let ident = gpu.upload(&perm);
            run(
                gpu.stream(),
                &SOL,
                "spark_split",
                grid(n_win, bh_n),
                [256, 1, 1],
                &[
                    Arg::Ptr(feat_dev.ptr()),
                    Arg::Ptr(ident.ptr()),
                    Arg::Ptr(out_dev.ptr()),
                    Arg::Ptr(bins_dev.ptr()),
                    Arg::I32(n as i32),
                    Arg::I32(win as i32),
                    Arg::I32(total as i32),
                ],
            );
            let split = gpu.download(&out_dev);
            for bh in 0..bh_n {
                for wi in 0..n_win {
                    let p0 = wi * win;
                    let cnt = (n - p0).min(win);
                    let got = &split[bh * total + p0..bh * total + p0 + cnt];
                    let mut sorted = got.to_vec();
                    sorted.sort_unstable();
                    assert_eq!(
                        sorted,
                        (p0 as i32..(p0 + cnt) as i32).collect::<Vec<_>>(),
                        "{what}: split permutation"
                    );
                    if cnt <= win / 2 {
                        assert_eq!(
                            got,
                            &sorted[..],
                            "{what}: a window at most half full is copied"
                        );
                        continue;
                    }
                    // host direction from the same sampled covariance
                    let fr = |row: usize, e: usize| gf[(bh * (n + 1) + row) * 16 + e];
                    let step = if cnt > 512 { cnt / 512 } else { 1 };
                    let sc = 512.min(cnt / step);
                    let mut cov = [[0f32; 16]; 16];
                    let mut sum = [0f32; 16];
                    for j in 0..sc {
                        let row = p0 + j * step;
                        for r in 0..16 {
                            for cc in 0..16 {
                                cov[r][cc] = fr(row, r).mul_add(fr(row, cc), cov[r][cc]);
                            }
                            sum[r] += fr(row, r);
                        }
                    }
                    let mut cv = [[0f32; 16]; 16];
                    for r in 0..16 {
                        let md = sum[r] / sc as f32;
                        for cc in 0..16 {
                            cv[r][cc] = cov[cc][r] - md * sum[cc];
                        }
                    }
                    let v = power16(&cv, 16);
                    let bin = |row: usize| {
                        let dot: f32 = (0..16).map(|e| fr(row, e) * v[e]).sum();
                        ((dot + 1.0) * 511.5).round_ties_even().clamp(0.0, 1023.0) as i32
                    };
                    let half = win / 2;
                    let left_max = got[..half].iter().map(|&r| bin(r as usize)).max().unwrap();
                    let right_min = got[half..].iter().map(|&r| bin(r as usize)).min().unwrap();
                    assert!(
                        left_max <= right_min + 1,
                        "{what}: split bins left max {left_max}, right min {right_min}"
                    );
                }
            }
        }
    }

    struct SparkCase {
        name: &'static str,
        f16: bool,
        t: usize,
        sink_blocks: i32,
        topk_permille: u32,
        reblock: bool,
        reweight: bool,
    }

    #[test]
    fn test_xpu_spark_launcher_matches_host_pipeline() {
        let Some(gpu) = Gpu::open() else { return };
        // These check the INT8 / sparse intermediates; without 16-wide DPAS the launchers run
        // exact attention instead.
        if !unsafe { super::runtime::stream_supports_xmx16(gpu.stream()) } {
            return;
        }
        let cases = [
            SparkCase {
                name: "spark bf16 reblock + reweight top-25%",
                f16: false,
                t: 2200,
                sink_blocks: 1,
                topk_permille: 250,
                reblock: true,
                reweight: true,
            },
            SparkCase {
                name: "spark fp16 reblock + reweight tau",
                f16: true,
                t: 1300,
                sink_blocks: 2,
                topk_permille: 0,
                reblock: true,
                reweight: true,
            },
            SparkCase {
                name: "spark fp16 reblock only tau",
                f16: true,
                t: 1500,
                sink_blocks: 2,
                topk_permille: 0,
                reblock: true,
                reweight: false,
            },
            SparkCase {
                name: "spark bf16 reweight only top-25%",
                f16: false,
                t: 1000,
                sink_blocks: 0,
                topk_permille: 250,
                reblock: false,
                reweight: true,
            },
            SparkCase {
                name: "spark fp16 neither top-25%",
                f16: true,
                t: 1000,
                sink_blocks: 1,
                topk_permille: 250,
                reblock: false,
                reweight: false,
            },
        ];
        for (ci, cs) in cases.iter().enumerate() {
            let d = Dims {
                b: 2,
                t: cs.t,
                tk: cs.t,
                h: 3,
            };
            let p = d.plan();
            let x = clustered(&d, 8, 6.0, !cs.reblock, 41 + ci as u32, cs.f16);
            let dq = upload_qkv(&gpu, &x, &d, cs.f16);
            let scale = 1.0 / (HD as f32).sqrt();
            let tau = 0.8f32;
            let topk = if cs.topk_permille > 0 {
                topk_count(p.ntb, cs.sink_blocks as usize, cs.topk_permille)
            } else {
                -1
            };
            let ws = gpu.alloc::<u8>(unsafe {
                spark_attn_workspace_bytes(d.b as i32, d.t as i32, d.h as i32)
            });
            let out = gpu.alloc::<u16>(d.b * d.t * d.h * OPAD);
            unsafe {
                launch_spark_attn_strided(
                    dq.q(),
                    dq.k(),
                    dq.v(),
                    out.ptr_mut(),
                    ws.ptr_mut(),
                    d.b as i32,
                    d.t as i32,
                    d.h as i32,
                    HD as i32,
                    if cs.f16 { 1 } else { 2 },
                    tau,
                    scale,
                    cs.sink_blocks,
                    topk,
                    i32::from(cs.reblock),
                    i32::from(cs.reweight),
                    dq.qs[0],
                    dq.qs[1],
                    dq.qs[2],
                    dq.ks[0],
                    dq.ks[1],
                    dq.ks[2],
                    dq.ks[0],
                    dq.ks[1],
                    dq.ks[2],
                    (d.t * d.h * OPAD) as i64,
                    (d.h * OPAD) as i64,
                    OPAD as i64,
                    gpu.stream(),
                );
            }
            let got = read_out(&gpu, &out, &d, cs.f16);
            let wsb = gpu.download(&ws);
            let sink_tok = (cs.sink_blocks as usize * BLK).min(d.t);
            let sp = SparkPlan::new(d.b, d.t, d.h, sink_tok);
            let ordered = cs.reblock || cs.reweight;
            let ord: Option<Vec<i32>> = ordered.then(|| {
                (0..d.bh() * d.t)
                    .map(|i| rd_u32(&wsb, sp.ord, i) as i32)
                    .collect()
            });
            if let Some(o) = &ord {
                for bh in 0..d.bh() {
                    let mut s = o[bh * d.t..(bh + 1) * d.t].to_vec();
                    if !cs.reblock {
                        assert_eq!(
                            s,
                            (0..d.t as i32).collect::<Vec<_>>(),
                            "{}: identity order",
                            cs.name
                        );
                    }
                    s.sort_unstable();
                    assert_eq!(
                        s,
                        (0..d.t as i32).collect::<Vec<_>>(),
                        "{}: order is a permutation",
                        cs.name
                    );
                }
            }
            let prep = Prep {
                ord: ord.clone(),
                blen: None,
                kbias: None,
                tau,
                scale_log2: scale * LOG2E,
            };
            let tail = if ordered && cs.reweight { 2 } else { 1 };
            let rc = RouteCfg {
                tail,
                sink: [0, cs.sink_blocks, 0, cs.sink_blocks],
                diag_lo: if ordered { 0 } else { -1 },
                diag_span: if ordered { 0 } else { 2 },
                scale_log2: scale * LOG2E,
                summary: tail == 2,
            };
            let cos = check_run(cs.name, &x, &d, &wsb, &got, &prep, &rc, topk, cs.f16, scale);
            assert!(
                cos > 0.97,
                "{}: cosine {cos} against exact attention",
                cs.name
            );
        }
    }

    /// The attention dispatcher under the SolSparse and SparkSparse policies (default options:
    /// tau 1.0, no sinks, Spark-Reblock and Spark-Reweight on) runs these launchers: its output
    /// through padded strides equals a direct launcher call with the parameters it derives, and
    /// stays close to exact attention. Spark runs at 1024 tokens: longer sequences take the coarse
    /// split, which places the rows of its median bin in arrival order (as CUDA does), so two runs
    /// need not match bit for bit.
    #[test]
    fn test_xpu_sol_and_spark_dispatch_through_attention_policy() {
        use crate::{AttentionPrecisionPolicy as P, AttentionStepGuard};
        let Some(gpu) = Gpu::open() else { return };
        let (b, h) = (2usize, 2usize);
        for (case, (policy, bf)) in [
            (P::SolSparse, true),
            (P::SparkSparse, false),
            (P::SparkSparse, true),
        ]
        .into_iter()
        .enumerate()
        {
            let what = format!("{} {}", policy.as_str(), if bf { "bf16" } else { "fp16" });
            let sq = if policy == P::SolSparse { 1100 } else { 1024 };
            let d = Dims {
                b,
                t: sq,
                tk: sq,
                h,
            };
            let x = clustered(&d, 6, 6.0, policy == P::SolSparse, 61 + case as u32, !bf);
            let enc = |v: &[f32]| v.iter().map(|&a| bits_elem(a, !bf)).collect::<Vec<u16>>();
            // token rows padded by 8 elements, a 16-element offset per batch
            let row = (h * HD + 8) as i64;
            let st = [sq as i64 * row + 16, row, HD as i64];
            let place = |vals: &[u16]| {
                let mut out = vec![0u16; (b as i64 * st[0]) as usize];
                for bi in 0..b {
                    for s in 0..sq {
                        for hi in 0..h {
                            let src = ((bi * sq + s) * h + hi) * HD;
                            let dst =
                                (bi as i64 * st[0] + s as i64 * st[1] + hi as i64 * st[2]) as usize;
                            out[dst..dst + HD].copy_from_slice(&vals[src..src + HD]);
                        }
                    }
                }
                gpu.upload(&out)
            };
            let (q, k, v) = (place(&enc(&x.q)), place(&enc(&x.k)), place(&enc(&x.v)));
            let len = (b as i64 * st[0]) as usize;
            // Neither call writes the padding, so both outputs start zeroed.
            let (out_disp, out_direct) =
                (gpu.upload(&vec![0u16; len]), gpu.upload(&vec![0u16; len]));
            const WS: usize = 8 << 20;
            let ws = gpu.alloc::<u8>(WS);
            let attn = if bf {
                crate::flash_attn_bf16_strided_out_checked
            } else {
                crate::flash_attn_f16_strided_out_checked
            };
            {
                let _g = AttentionStepGuard::new(policy, 1, 4);
                unsafe {
                    crate::dk_set_attention_workspace(ws.ptr_mut(), WS);
                    let r = attn(
                        q.ptr(),
                        st[0] as usize,
                        st[1] as usize,
                        k.ptr(),
                        st[0] as usize,
                        st[1] as usize,
                        v.ptr(),
                        st[0] as usize,
                        st[1] as usize,
                        out_disp.ptr_mut(),
                        st[0] as usize,
                        st[1] as usize,
                        b,
                        sq,
                        sq,
                        h,
                        h,
                        HD,
                        false,
                        gpu.stream(),
                    );
                    crate::dk_set_attention_workspace(std::ptr::null_mut(), 0);
                    r.unwrap_or_else(|e| panic!("{what}: {e}"));
                }
            }
            let ws2 = gpu.alloc::<u8>(WS);
            let scale = 1.0 / (HD as f32).sqrt();
            let elem = if bf { 2 } else { 1 };
            unsafe {
                if policy == P::SolSparse {
                    launch_sol_attn_strided(
                        q.ptr(),
                        k.ptr(),
                        v.ptr(),
                        out_direct.ptr_mut(),
                        ws2.ptr_mut(),
                        b as i32,
                        sq as i32,
                        sq as i32,
                        h as i32,
                        128,
                        elem,
                        1.0,
                        scale,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        0,
                        gpu.stream(),
                        std::ptr::null(),
                        -1,
                    );
                } else {
                    launch_spark_attn_strided(
                        q.ptr(),
                        k.ptr(),
                        v.ptr(),
                        out_direct.ptr_mut(),
                        ws2.ptr_mut(),
                        b as i32,
                        sq as i32,
                        h as i32,
                        128,
                        elem,
                        1.0,
                        scale,
                        0,
                        -1,
                        1,
                        1,
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        gpu.stream(),
                    );
                }
            }
            let (got, want) = (gpu.download(&out_disp), gpu.download(&out_direct));
            assert!(
                got == want,
                "{what}: dispatcher output differs from the direct launcher call"
            );
            let mut logical = vec![0f32; b * sq * h * HD];
            for bi in 0..b {
                for s in 0..sq {
                    for hi in 0..h {
                        let src =
                            (bi as i64 * st[0] + s as i64 * st[1] + hi as i64 * st[2]) as usize;
                        for c in 0..HD {
                            let bits = got[src + c];
                            logical[((bi * sq + s) * h + hi) * HD + c] =
                                if bf { bf16_val(bits) } else { f16_val(bits) };
                        }
                    }
                }
            }
            let cos = cosine_vs_exact(&x, &d, &logical, scale, &Prep::default());
            println!("{what}: through the dispatcher, cosine {cos:.5} against exact attention");
            assert!(cos > 0.98, "{what}: cosine {cos} against exact attention");
        }
    }

    /// Mean milliseconds per call of `f` over `iters` back-to-back calls.
    fn time_ms(gpu: &Gpu, iters: usize, mut f: impl FnMut()) -> f64 {
        // the first call may build the programs; then 100 ms of calls so the GPU clocks ramp up
        f();
        gpu.sync();
        let w0 = std::time::Instant::now();
        while w0.elapsed().as_secs_f64() < 0.1 {
            f();
            gpu.sync();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e3 / iters as f64
    }

    /// Speed against the exact FlashAttention-2 kernel at Wan 1.3B's shape (12 heads, 3120
    /// tokens) and at 4096 + 512 tokens with 24 heads (the 512 conditioning tokens as 8 sink
    /// blocks), BF16, top-25% routing. Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_xpu_sol_spark_vs_fa2() {
        let Some(gpu) = Gpu::open() else { return };
        for &(t, h, sink_blocks) in &[(3120usize, 12usize, 0i32), (4608, 24, 8)] {
            let d = Dims { b: 1, t, tk: t, h };
            let n = d.b * t * h * HD;
            let x = clustered(&d, 16, 4.0, false, 3, false);
            let up = |v: &[f32]| gpu.upload(&v.iter().map(|&a| bf16_bits(a)).collect::<Vec<u16>>());
            let (q, k, v) = (up(&x.q), up(&x.k), up(&x.v));
            let out = gpu.alloc::<u16>(n);
            let st = [(t * h * HD) as i64, (h * HD) as i64, HD as i64];
            let scale = 1.0 / (HD as f32).sqrt();
            let ntb = t.div_ceil(BLK);
            let topk = topk_count(ntb, sink_blocks as usize, 250);
            let iters = 20;
            let fa2 = time_ms(&gpu, iters, || unsafe {
                assert!(crate::xpu::attention::dk_fa2_fwd(
                    q.ptr(),
                    st[0],
                    st[1],
                    st[2],
                    k.ptr(),
                    st[0],
                    st[1],
                    st[2],
                    v.ptr(),
                    st[0],
                    st[1],
                    st[2],
                    out.ptr_mut(),
                    st[0],
                    st[1],
                    st[2],
                    1,
                    t as i32,
                    t as i32,
                    h as i32,
                    h as i32,
                    128,
                    1,
                    0,
                    gpu.stream(),
                ));
            });
            let ws = gpu.alloc::<u8>(unsafe { spark_attn_workspace_bytes(1, t as i32, h as i32) });
            let spark = |reblock: i32, reweight: i32| {
                time_ms(&gpu, iters, || unsafe {
                    launch_spark_attn_strided(
                        q.ptr(),
                        k.ptr(),
                        v.ptr(),
                        out.ptr_mut(),
                        ws.ptr_mut(),
                        1,
                        t as i32,
                        h as i32,
                        128,
                        2,
                        1.0,
                        scale,
                        sink_blocks,
                        topk,
                        reblock,
                        reweight,
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        st[0],
                        st[1],
                        st[2],
                        gpu.stream(),
                    );
                })
            };
            let spark_full = spark(1, 1);
            let spark_reblock_only = spark(1, 0);
            let spark_reweight = spark(0, 1);
            let spark_plain = spark(0, 0);
            let sol = time_ms(&gpu, iters, || unsafe {
                launch_sol_attn_strided(
                    q.ptr(),
                    k.ptr(),
                    v.ptr(),
                    out.ptr_mut(),
                    ws.ptr_mut(),
                    1,
                    t as i32,
                    t as i32,
                    h as i32,
                    128,
                    2,
                    1.0,
                    scale,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    0,
                    sink_blocks,
                    0,
                    sink_blocks,
                    0,
                    st[0],
                    st[1],
                    st[2],
                    st[0],
                    st[1],
                    st[2],
                    st[0],
                    st[1],
                    st[2],
                    st[0],
                    st[1],
                    st[2],
                    0,
                    gpu.stream(),
                    std::ptr::null(),
                    topk,
                );
            });
            // stage split of the Sol-Attn call
            let c = Call {
                b: 1,
                t,
                tk: t,
                h,
                f16: 0,
                p: d.plan(),
                w: ws.ptr_mut(),
                stream: gpu.stream(),
            };
            let null = std::ptr::null();
            let prep = time_ms(&gpu, iters, || unsafe {
                preprocess(
                    &c,
                    q.ptr(),
                    st,
                    k.ptr(),
                    st,
                    v.ptr(),
                    st,
                    null,
                    null,
                    null,
                    1.0,
                    scale * LOG2E,
                );
            });
            let ropts = RouteOpts {
                tail: 1,
                sink: [0, sink_blocks, 0, sink_blocks],
                q_offset: 0,
                scale_log2: scale * LOG2E,
                topk_count: topk,
            };
            let rex = time_ms(&gpu, iters, || unsafe {
                route_exact(&c, out.ptr_mut(), st, null, null, &ropts)
            });
            let sp = SparkPlan::new(1, t, h, sink_blocks as usize * BLK);
            let reblock = time_ms(&gpu, iters, || unsafe {
                spark_reblock(
                    &c,
                    &sp,
                    q.ptr(),
                    st,
                    k.ptr(),
                    st,
                    sink_blocks as usize * BLK,
                    true,
                )
            });
            println!(
                "T {t} H {h} sinks {sink_blocks} top-k {topk} of {ntb} blocks, BF16: dk_fa2_fwd {fa2:.3} ms; \
                 spark (reblock + reweight) {spark_full:.3} ms ({:.2}x); spark (reblock only) {spark_reblock_only:.3} ms; \
                 spark (reweight only) {spark_reweight:.3} ms; spark (neither) {spark_plain:.3} ms ({:.2}x); \
                 sol {sol:.3} ms ({:.2}x); stages: preprocess+vtranspose {prep:.3} ms, route+exact {rex:.3} ms, \
                 reblock {reblock:.3} ms",
                fa2 / spark_full,
                fa2 / spark_plain,
                fa2 / sol
            );
        }
    }
}
