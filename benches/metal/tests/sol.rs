//! Sol-Attn and Spark-Attn block-sparse attention against host ports of the CUDA kernels' math.
//!
//! Every stage leaves its carriers in the workspace at the offsets `sol_attn_plan` reports, so
//! each stage is checked on its own: preprocess carriers against the host preprocess port (int8
//! bytes and scales exactly), the routed block lists against the host route port fed the device
//! carriers (exactly), the summary keys and the Spark-Reblock row order against their ports, and
//! the output against the host exact-stage port fed the device carriers and lists. The whole
//! pipeline is checked against FP64 exact attention on clustered inputs, where top-25% routing
//! keeps almost all of the softmax mass.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null;

const HD: usize = 128;
const BLK: usize = 64;
const NEG: f32 = -3.0e38;
const LOG2E: f32 = std::f32::consts::LOG2_E;

// ---------------------------------------------------------------------------------------------
// Layout helpers
// ---------------------------------------------------------------------------------------------

/// Slot names of `sol_attn_plan`, in its output order.
const PLAN_NAMES: [&str; 47] = [
    "Tp",
    "NTB",
    "NPAD",
    "NQ",
    "qiP",
    "qs",
    "kiP",
    "ksb",
    "vTi",
    "vsc",
    "kciP",
    "kcs",
    "vcT",
    "thr",
    "cen8",
    "cens",
    "idx",
    "cnt",
    "oPart",
    "mPart",
    "lPart",
    "statsV",
    "qmean",
    "vRow",
    "tokIdx",
    "tokCnt",
    "tokRef",
    "tokHist",
    "tokBits",
    "tokTiles",
    "tokTileCnt",
    "gCen8",
    "gCens",
    "gRef",
    "gBits",
    "tokPartO",
    "tokPartM",
    "tokPartL",
    "skiP",
    "sksb",
    "svT",
    "scratch",
    "rkiP",
    "rksb",
    "rvRow",
    "stage",
    "total",
];

struct Plan(Vec<i64>);

impl Plan {
    fn new(b: usize, t: usize, tk: usize, h: usize) -> Self {
        let mut v = vec![0i64; 64];
        let n = unsafe {
            kernels::sol_attn_plan(
                b as i32,
                t as i32,
                tk as i32,
                h as i32,
                0,
                v.as_mut_ptr(),
                64,
            )
        };
        assert_eq!(n, 47, "sol_attn_plan value count");
        v.truncate(47);
        Plan(v)
    }

    fn at(&self, name: &str) -> usize {
        self.0[PLAN_NAMES.iter().position(|&n| n == name).unwrap()] as usize
    }

    /// Bytes of a slot (up to the next slot's offset).
    fn len(&self, name: &str) -> usize {
        let i = PLAN_NAMES.iter().position(|&n| n == name).unwrap();
        self.0[i + 1] as usize - self.0[i] as usize
    }
}

#[derive(Clone, Copy)]
struct Dims {
    b: usize,
    t: usize,
    tk: usize,
    h: usize,
    tp: usize,
    ntb: usize,
    npad: usize,
    nq: usize,
}

impl Dims {
    fn new(b: usize, t: usize, tk: usize, h: usize) -> Self {
        let ntb = tk.div_ceil(BLK);
        Dims {
            b,
            t,
            tk,
            h,
            tp: ntb * BLK,
            ntb,
            npad: ntb.div_ceil(64) * 64,
            nq: t.div_ceil(BLK),
        }
    }

    fn bh(&self) -> usize {
        self.b * self.h
    }
}

/// A [B, S, H, 128] view into a flat buffer: (b, s, h, d) at base + b sb + s st + h sh + d.
#[derive(Clone, Copy)]
struct View {
    base: usize,
    sb: usize,
    st: usize,
    sh: usize,
}

impl View {
    fn packed(s: usize, h: usize) -> Self {
        View {
            base: 0,
            sb: s * h * HD,
            st: h * HD,
            sh: HD,
        }
    }

    fn at(&self, b: usize, s: usize, h: usize, d: usize) -> usize {
        self.base + b * self.sb + s * self.st + h * self.sh + d
    }
}

fn perm_d(d: usize) -> usize {
    let (kc, rem) = (d >> 5, d & 31);
    let (h, r2) = (rem >> 4, rem & 15);
    kc * 32 + 8 * (r2 >> 2) + 4 * h + (r2 & 3)
}

fn perm_key(p: usize) -> usize {
    16 * (p >> 4) + 4 * ((p & 7) >> 1) + 2 * ((p >> 3) & 1) + (p & 1)
}

fn vt_at(block: usize, ch: usize) -> usize {
    (block * HD + ch) * BLK
}

fn q8(x: f32, inv: f32) -> i8 {
    (x * inv).round_ties_even().clamp(-127.0, 127.0) as i8
}

fn block_len(blen: Option<&[i32]>, n: usize, t: usize) -> usize {
    let rem = BLK.min(t - n * BLK);
    blen.map_or(rem, |bl| rem.min(bl[n].max(1) as usize))
}

/// The 128-thread tree sum of the CUDA kernels' `block_sum128`.
fn tree_sum128(x: &[f32]) -> f32 {
    let mut s = x.to_vec();
    let mut w = 64;
    while w > 0 {
        for d in 0..w {
            s[d] += s[d + w];
        }
        w >>= 1;
    }
    s[0]
}

/// A simdgroup xor butterfly sum over the given lane offsets; every lane ends with the same value.
fn butterfly(mut lanes: Vec<f32>, offs: &[usize]) -> Vec<f32> {
    for &o in offs {
        lanes = (0..lanes.len()).map(|l| lanes[l] + lanes[l ^ o]).collect();
    }
    lanes
}

fn round_elem(v: f32, f16: bool) -> f32 {
    if f16 {
        rh(v)
    } else {
        rb(v)
    }
}

fn upload(gpu: &Gpu, v: &[f32], f16: bool) -> Buf {
    gpu.u16s(&if f16 { f16s(v) } else { bf16s(v) })
}

fn read_elem(buf: &Buf, n: usize, f16: bool) -> Vec<f32> {
    if f16 {
        buf.read_f16(n)
    } else {
        buf.read_bf16(n)
    }
}

fn rd_u8(ws: &Buf, off: usize, n: usize) -> Vec<u8> {
    ws.mem.download_vec::<u8>(off, n).expect("download")
}

fn rd_i8(ws: &Buf, off: usize, n: usize) -> Vec<i8> {
    rd_u8(ws, off, n).into_iter().map(|x| x as i8).collect()
}

fn rd_f32(ws: &Buf, off: usize, n: usize) -> Vec<f32> {
    rd_u8(ws, off, n * 4)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rd_u16(ws: &Buf, off: usize, n: usize) -> Vec<u16> {
    rd_u8(ws, off, n * 2)
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn rd_u32(ws: &Buf, off: usize, n: usize) -> Vec<u32> {
    rd_u8(ws, off, n * 4)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rd_i32(ws: &Buf, off: usize, n: usize) -> Vec<i32> {
    rd_u32(ws, off, n).into_iter().map(|x| x as i32).collect()
}

// ---------------------------------------------------------------------------------------------
// Host port: preprocess and V transpose
// ---------------------------------------------------------------------------------------------

/// The workspace carriers (see the layout table in sol.metal); ksb / sksb as (scale, bias) pairs.
#[derive(Clone, Default)]
struct Carriers {
    qi: Vec<i8>,
    qs: Vec<f32>,
    ki: Vec<i8>,
    ksb: Vec<f32>,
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

fn read_carriers(ws: &Buf, pl: &Plan, dm: &Dims) -> Carriers {
    let (bh, tok) = (dm.bh(), dm.b * dm.t * dm.h);
    Carriers {
        qi: rd_i8(ws, pl.at("qiP"), tok * HD),
        qs: rd_f32(ws, pl.at("qs"), tok),
        ki: rd_i8(ws, pl.at("kiP"), bh * dm.tp * HD),
        ksb: rd_f32(ws, pl.at("ksb"), bh * dm.tp * 2),
        vt: rd_i8(ws, pl.at("vTi"), bh * HD * dm.tp),
        vsc: rd_f32(ws, pl.at("vsc"), bh * HD),
        kci: rd_i8(ws, pl.at("kciP"), bh * dm.npad * HD),
        kcs: rd_f32(ws, pl.at("kcs"), bh * dm.npad),
        vct: rd_u16(ws, pl.at("vcT"), bh * HD * dm.npad),
        thr: rd_f32(ws, pl.at("thr"), bh * dm.nq),
        cen8: rd_i8(ws, pl.at("cen8"), bh * dm.nq * HD),
        cens: rd_f32(ws, pl.at("cens"), bh * dm.nq),
        qmean: rd_f32(ws, pl.at("qmean"), bh * dm.nq * HD),
    }
}

struct Qkv<'a> {
    q: &'a [f32],
    qv: View,
    k: &'a [f32],
    kv: View,
    v: &'a [f32],
    vv: View,
}

struct PrepCfg<'a> {
    blen: Option<&'a [i32]>,
    kbias: Option<&'a [f32]>,
    ord: Option<&'a [i32]>,
    tau: f32,
    log2s: f32,
}

/// Quantizes one 64-row tile of queries (rows past len are zero): per-token scale and perm_d'd
/// int8 row, the centroid and its quantization.
#[allow(clippy::too_many_arguments)]
fn host_q_tile(
    rows: &[Vec<f32>],
    len: usize,
    nrows: usize,
    qi: &mut [i8],
    qs: &mut [f32],
    tok0: usize,
    h: usize,
    head: usize,
    cen8: &mut [i8],
    cens: &mut f32,
) -> Vec<f32> {
    for t in 0..nrows {
        let live = t < len;
        let row = &rows[t];
        let a = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let sc = if live { (a / 127.0).max(1e-8) } else { 0.0 };
        qs[(tok0 + t) * h + head] = sc;
        let inv = if live { 1.0 / sc } else { 0.0 };
        for d in 0..HD {
            qi[((tok0 + t) * h + head) * HD + perm_d(d)] = q8(row[d], inv);
        }
    }
    let mut c = vec![0.0f32; HD];
    for (d, cd) in c.iter_mut().enumerate() {
        let mut s = 0.0f32;
        for row in rows.iter().take(len) {
            s += row[d];
        }
        *cd = s / len as f32;
    }
    let csc = (c.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0).max(1e-8);
    for d in 0..HD {
        cen8[perm_d(d)] = q8(c[d], 1.0 / csc);
    }
    *cens = csc;
    c
}

/// Quantizes one 64-row tile of keys: stored row p takes source row perm_key(p), centred by km.
fn host_k_tile(
    rows: &[Vec<f32>],
    len: usize,
    km: &[f32],
    bias: Option<&[f32]>,
    ki: &mut [i8],
    ksb: &mut [f32],
) {
    for p in 0..BLK {
        let s = perm_key(p);
        let live = s < len;
        let row = &rows[s];
        let a = (0..HD).fold(0.0f32, |m, d| m.max((row[d] - km[d]).abs()));
        let sc = (a / 127.0).max(1e-8);
        let b = match bias {
            Some(bs) if live => bs[s],
            _ => 0.0,
        };
        ksb[p * 2] = if live { sc } else { 0.0 };
        ksb[p * 2 + 1] = if live { b } else { NEG };
        for d in 0..HD {
            ki[p * HD + perm_d(d)] = if live {
                q8(row[d] - km[d], 1.0 / sc)
            } else {
                0
            };
        }
    }
}

fn host_preprocess(dm: &Dims, x: &Qkv, cfg: &PrepCfg) -> Carriers {
    let Dims {
        b: _,
        t,
        tk,
        h,
        tp,
        ntb,
        npad,
        nq,
    } = *dm;
    let bh = dm.bh();
    let row_of = |bhi: usize, len_t: usize, pos: usize| -> usize {
        cfg.ord.map_or(pos, |o| o[bhi * len_t + pos] as usize)
    };
    let mut c = Carriers {
        qi: vec![0; dm.b * t * h * HD],
        qs: vec![0.0; dm.b * t * h],
        ki: vec![0; bh * tp * HD],
        ksb: vec![0.0; bh * tp * 2],
        vt: vec![0; bh * HD * tp],
        vsc: vec![0.0; bh * HD],
        kci: vec![0; bh * npad * HD],
        kcs: vec![0.0; bh * npad],
        vct: vec![0; bh * HD * npad],
        thr: vec![0.0; bh * nq],
        cen8: vec![0; bh * nq * HD],
        cens: vec![0.0; bh * nq],
        qmean: vec![0.0; bh * nq * HD],
    };
    for bhi in 0..bh {
        let (batch, head) = (bhi / h, bhi % h);
        // pooled K means, V sums, V |max|
        let mut kc = vec![0.0f32; npad * HD];
        let mut vamax = vec![0.0f32; HD];
        for n in 0..ntb {
            let len = block_len(cfg.blen, n, tk);
            for d in 0..HD {
                let (mut sk, mut sv) = (0.0f32, 0.0f32);
                for i in 0..len {
                    let r = row_of(bhi, tk, n * BLK + i);
                    let kk = x.k[x.kv.at(batch, r, head, d)];
                    let vv = x.v[x.vv.at(batch, r, head, d)];
                    sk += kk;
                    sv += vv;
                    vamax[d] = vamax[d].max(vv.abs());
                }
                kc[n * HD + d] = sk / len as f32;
                c.vct[(bhi * HD + d) * npad + n] = f32_to_bf16(sv);
            }
        }
        let mut kmean = vec![0.0f32; HD];
        let mut kcvar = vec![0.0f32; HD];
        for d in 0..HD {
            let (mut sm, mut ss) = (0.0f32, 0.0f32);
            for n in 0..ntb {
                let v = kc[n * HD + d];
                sm += v;
                ss = v.mul_add(v, ss);
            }
            let m = sm / ntb as f32;
            kmean[d] = m;
            c.vsc[bhi * HD + d] = (vamax[d] / 127.0).max(1e-8);
            kcvar[d] = (-m).mul_add(m, ss / ntb as f32).max(0.0);
        }
        for n in 0..npad {
            let live = n < ntb;
            let xs: Vec<f32> = (0..HD)
                .map(|d| if live { kc[n * HD + d] - kmean[d] } else { 0.0 })
                .collect();
            let sc = (xs.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-12);
            c.kcs[bhi * npad + n] = if live { sc } else { 0.0 };
            for d in 0..HD {
                c.kci[(bhi * npad + n) * HD + perm_d(d)] =
                    if live { q8(xs[d], 1.0 / sc) } else { 0 };
            }
        }
        // queries
        for qb in 0..nq {
            let t0 = qb * BLK;
            let len = block_len(cfg.blen, qb, t);
            let nrows = BLK.min(t - t0);
            let rows: Vec<Vec<f32>> = (0..BLK)
                .map(|i| {
                    if i < len {
                        let r = row_of(bhi, t, t0 + i);
                        (0..HD).map(|d| x.q[x.qv.at(batch, r, head, d)]).collect()
                    } else {
                        vec![0.0; HD]
                    }
                })
                .collect();
            let qrow = bhi * nq + qb;
            let mut cens = 0.0;
            let cm = host_q_tile(
                &rows,
                len,
                nrows,
                &mut c.qi,
                &mut c.qs,
                batch * t + t0,
                h,
                head,
                &mut c.cen8[qrow * HD..(qrow + 1) * HD],
                &mut cens,
            );
            c.cens[qrow] = cens;
            c.qmean[qrow * HD..(qrow + 1) * HD].copy_from_slice(&cm);
            let prod: Vec<f32> = (0..HD).map(|d| cm[d] * cm[d] * kcvar[d]).collect();
            let var = tree_sum128(&prod);
            c.thr[qrow] = cfg.tau * (var * cfg.log2s).mul_add(cfg.log2s, 1e-6).sqrt();
        }
        // keys
        for n in 0..ntb {
            let t0 = n * BLK;
            let len = block_len(cfg.blen, n, tk);
            let rows: Vec<Vec<f32>> = (0..BLK)
                .map(|i| {
                    if i < len {
                        let r = row_of(bhi, tk, t0 + i);
                        (0..HD).map(|d| x.k[x.kv.at(batch, r, head, d)]).collect()
                    } else {
                        vec![0.0; HD]
                    }
                })
                .collect();
            let bias = cfg.kbias.map(|kb| &kb[batch * tk + t0..]);
            let dst0 = bhi * tp + n * BLK;
            host_k_tile(
                &rows,
                len,
                &kmean,
                bias,
                &mut c.ki[dst0 * HD..(dst0 + BLK) * HD],
                &mut c.ksb[dst0 * 2..(dst0 + BLK) * 2],
            );
        }
        // V^T
        for n in 0..ntb {
            for ch in 0..HD {
                let inv = 1.0 / c.vsc[bhi * HD + ch];
                for tt in 0..BLK {
                    let pos = n * BLK + tt;
                    let val = if pos < tk {
                        let r = row_of(bhi, tk, pos);
                        q8(x.v[x.vv.at(batch, r, head, ch)], inv)
                    } else {
                        0
                    };
                    c.vt[bhi * HD * tp + vt_at(n, ch) + perm_d(tt)] = val;
                }
            }
        }
    }
    c
}

/// Asserts the device carriers equal the host port's: int8 bytes and the integer-valued pooled
/// sums exactly, f32 scales to within `rel` (division and square-root rounding).
fn assert_carriers(what: &str, got: &Carriers, want: &Carriers) {
    fn bytes(what: &str, name: &str, g: &[i8], w: &[i8]) {
        assert_eq!(g.len(), w.len());
        let bad: Vec<usize> = (0..g.len()).filter(|&i| g[i] != w[i]).collect();
        assert!(
            bad.is_empty(),
            "{what}: {name}: {} of {} bytes differ, first at {} (got {}, want {})",
            bad.len(),
            g.len(),
            bad[0],
            g[bad[0]],
            w[bad[0]]
        );
    }
    fn floats(what: &str, name: &str, g: &[f32], w: &[f32]) {
        assert_eq!(g.len(), w.len());
        for i in 0..g.len() {
            let ok = (g[i] - w[i]).abs() <= 1e-6 * w[i].abs() || g[i] == w[i];
            assert!(ok, "{what}: {name}[{i}] got {}, want {}", g[i], w[i]);
        }
    }
    bytes(what, "qiP", &got.qi, &want.qi);
    floats(what, "qs", &got.qs, &want.qs);
    bytes(what, "kiP", &got.ki, &want.ki);
    floats(what, "ksb", &got.ksb, &want.ksb);
    bytes(what, "vTi", &got.vt, &want.vt);
    floats(what, "vsc", &got.vsc, &want.vsc);
    bytes(what, "kciP", &got.kci, &want.kci);
    floats(what, "kcs", &got.kcs, &want.kcs);
    assert_eq!(got.vct, want.vct, "{what}: vcT");
    floats(what, "thr", &got.thr, &want.thr);
    bytes(what, "cen8", &got.cen8, &want.cen8);
    floats(what, "cens", &got.cens, &want.cens);
    floats(what, "qmean", &got.qmean, &want.qmean);
}

// ---------------------------------------------------------------------------------------------
// Host port: route and top-k threshold
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct RouteCfg<'a> {
    sink_s: i32,
    sink_e: i32,
    sink_qs: i32,
    sink_qe: i32,
    diag_lo: i32,
    diag_span: i32,
    tail: i32,
    topk: i32,
    log2s: f32,
    blen: Option<&'a [i32]>,
}

struct Route {
    /// Routed blocks per (b*h, query block): sinks first, then ascending.
    lists: Vec<Vec<u16>>,
    /// Unrouted non-sink blocks per (b*h, query block) as bits of [ceil(NTB / 32)] words.
    bits: Vec<Vec<u32>>,
    /// Routing threshold per (b*h, query block) (the top-k one under top-k).
    thr: Vec<f32>,
    /// Pooled-tail state per (b*h, query block): m, l x255 and o x255 / vsc (FP64 sums).
    m: Vec<f32>,
    l: Vec<f32>,
    o: Vec<f32>,
}

fn f16_code(score: f32) -> u32 {
    let u = f32_to_f16(score) as u32;
    if u & 0x8000 != 0 {
        !u & 0xffff
    } else {
        u | 0x8000
    }
}

fn f16_of_code(c: u32) -> f32 {
    let bits = if c & 0x8000 != 0 {
        c ^ 0x8000
    } else {
        !c & 0xffff
    };
    f16_to_f32(bits as u16)
}

/// The pooled score of centroid row (bh, qb) against pooled block n.
fn pooled_score(c: &Carriers, dm: &Dims, bhi: usize, qb: usize, n: usize, log2s: f32) -> f32 {
    let qr = &c.cen8[(bhi * dm.nq + qb) * HD..][..HD];
    let kr = &c.kci[(bhi * dm.npad + n) * HD..][..HD];
    let dot: i32 = qr.iter().zip(kr).map(|(&a, &b)| a as i32 * b as i32).sum();
    let qsc = c.cens[bhi * dm.nq + qb] * log2s;
    dot as f32 * qsc * c.kcs[bhi * dm.npad + n]
}

fn host_route(dm: &Dims, c: &Carriers, cfg: &RouteCfg) -> Route {
    let (bh, nq, ntb) = (dm.bh(), dm.nq, dm.ntb);
    let w = ntb.div_ceil(32);
    let mut r = Route {
        lists: vec![],
        bits: vec![],
        thr: vec![],
        m: vec![],
        l: vec![],
        o: vec![],
    };
    for bhi in 0..bh {
        for qb in 0..nq {
            let scores: Vec<f32> = (0..ntb)
                .map(|n| pooled_score(c, dm, bhi, qb, n, cfg.log2s))
                .collect();
            let pre = |n: usize| (n as i32) >= cfg.sink_s && (n as i32) < cfg.sink_e;
            let thr = if cfg.topk >= 0 {
                if cfg.topk == 0 {
                    3.0e38
                } else {
                    let mut codes: Vec<u32> = (0..ntb)
                        .filter(|&n| !pre(n))
                        .map(|n| f16_code(scores[n]))
                        .collect();
                    codes.sort_unstable_by(|a, b| b.cmp(a));
                    let cc = codes[cfg.topk as usize - 1];
                    let below = cc.saturating_sub(1);
                    0.5 * (f16_of_code(cc) + f16_of_code(below))
                }
            } else {
                c.thr[bhi * nq + qb]
            };
            r.thr.push(thr);
            let q_in_sink = (qb as i32) >= cfg.sink_qs && (qb as i32) < cfg.sink_qe;
            let mut list: Vec<u16> = (cfg.sink_s.max(0)..cfg.sink_e.min(ntb as i32))
                .map(|n| n as u16)
                .collect();
            let mut bits = vec![0u32; w];
            let mut unr = vec![];
            for n in 0..ntb {
                let routed = scores[n] >= thr
                    || ((n as i32).wrapping_sub(qb as i32).wrapping_sub(cfg.diag_lo) as u32)
                        <= cfg.diag_span as u32;
                let cand = !pre(n) && (q_in_sink || routed);
                if cand {
                    list.push(n as u16);
                } else if !pre(n) {
                    bits[n / 32] |= 1 << (n % 32);
                    unr.push(n);
                }
            }
            r.lists.push(list);
            r.bits.push(bits);
            let mut o = vec![0.0f64; HD];
            let (mut m, mut l) = (NEG, 0.0f64);
            if cfg.tail == 1 {
                m = unr.iter().fold(NEG, |a, &n| a.max(scores[n]));
                for &n in &unr {
                    let pr = ((scores[n] - m) as f64).exp2();
                    l += pr * block_len(cfg.blen, n, dm.tk) as f64;
                    for (ch, oc) in o.iter_mut().enumerate() {
                        *oc += pr * bf16_to_f32(c.vct[(bhi * HD + ch) * dm.npad + n]) as f64;
                    }
                }
            }
            r.m.push(m);
            r.l.push((l * 255.0) as f32);
            for (ch, oc) in o.iter().enumerate() {
                r.o.push((oc * 255.0 / c.vsc[bhi * HD + ch] as f64) as f32);
            }
        }
    }
    r
}

/// Reads the device's routed lists for every query block (the run must be a single pass).
fn read_lists(ws: &Buf, pl: &Plan, dm: &Dims) -> Vec<Vec<u16>> {
    let (bh, nq, ntb) = (dm.bh(), dm.nq, dm.ntb);
    assert!(
        pl.len("idx") >= bh * nq * ntb * 2,
        "the run spans more than one route pass"
    );
    let idx = rd_u16(ws, pl.at("idx"), bh * nq * ntb);
    let cnt = rd_i32(ws, pl.at("cnt"), bh * nq);
    (0..bh * nq)
        .map(|r| idx[r * ntb..r * ntb + cnt[r] as usize].to_vec())
        .collect()
}

fn assert_route(what: &str, ws: &Buf, pl: &Plan, dm: &Dims, want: &Route, check_tail: bool) {
    let got = read_lists(ws, pl, dm);
    for (i, (g, w)) in got.iter().zip(&want.lists).enumerate() {
        assert_eq!(
            g,
            w,
            "{what}: routed list of (b*h, query block) {:?}",
            (i / dm.nq, i % dm.nq)
        );
    }
    let n = dm.bh() * dm.nq;
    assert_eq!(
        rd_f32(ws, pl.at("thr"), n),
        want.thr,
        "{what}: routing thresholds"
    );
    if !check_tail {
        return;
    }
    let m = rd_f32(ws, pl.at("mPart"), n);
    let l = rd_f32(ws, pl.at("lPart"), n);
    let o: Vec<f32> = rd_u16(ws, pl.at("oPart"), n * HD)
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    assert_eq!(m, want.m, "{what}: pooled-tail max");
    assert_close(&format!("{what}: pooled-tail l"), &l, &want.l, 1e-3, 1e-2);
    let omax = want.o.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert_close(
        &format!("{what}: pooled-tail o"),
        &o,
        &want.o,
        1e-2 * omax.max(1.0),
        2e-2,
    );
}

// ---------------------------------------------------------------------------------------------
// Host port: exact stage
// ---------------------------------------------------------------------------------------------

/// One routed or summary tile: 64 key slots of int8 rows (stored order), their (scale, bias) and
/// the int8 V of each slot per channel.
struct Tile {
    k: Vec<i8>,
    sb: Vec<f32>,
    v: Vec<i8>,
}

fn tile_of(ki: &[i8], ksb: &[f32], vt: &[i8], row0: usize, vt0: usize) -> Tile {
    let mut v = vec![0i8; BLK * HD];
    for p in 0..BLK {
        for ch in 0..HD {
            v[p * HD + ch] = vt[vt0 + ch * BLK + perm_d(perm_key(p))];
        }
    }
    Tile {
        k: ki[row0 * HD..(row0 + BLK) * HD].to_vec(),
        sb: ksb[row0 * 2..(row0 + BLK) * 2].to_vec(),
        v,
    }
}

struct SummaryIn {
    ski: Vec<i8>,
    sksb: Vec<f32>,
    svt: Vec<i8>,
    bits: Vec<Vec<u32>>,
}

/// The exact stage as the CUDA kernel defines it, from route's handover state and lists; output
/// [B, T, H, 128] rounded to the storage type.
#[allow(clippy::too_many_arguments)]
fn host_exact(
    dm: &Dims,
    c: &Carriers,
    lists: &[Vec<u16>],
    parts: (&[f32], &[f32], &[f32]),
    ord: Option<&[i32]>,
    q_raster: bool,
    summary: Option<&SummaryIn>,
    log2s: f32,
    f16: bool,
    only: Option<&[usize]>,
) -> Vec<f32> {
    let Dims {
        t,
        h,
        tp,
        nq,
        ntb,
        npad,
        ..
    } = *dm;
    let (m_part, l_part, o_part) = parts;
    let mut out = vec![0.0f32; dm.b * t * h * HD];
    for bhi in 0..dm.bh() {
        let (batch, head) = (bhi / h, bhi % h);
        for qb in 0..nq {
            if only.is_some_and(|o| !o.contains(&qb)) {
                continue;
            }
            let qs_i = bhi * nq + qb;
            let mut tiles: Vec<Tile> = lists[qs_i]
                .iter()
                .map(|&kb| {
                    let kb = kb as usize;
                    tile_of(
                        &c.ki,
                        &c.ksb,
                        &c.vt,
                        bhi * tp + kb * BLK,
                        bhi * HD * tp + vt_at(kb, 0),
                    )
                })
                .collect();
            if let Some(sm) = summary {
                for base in (0..ntb).step_by(BLK) {
                    let bits = &sm.bits[qs_i];
                    let w0 = bits[base / 32];
                    let w1 = if base + 32 < ntb {
                        bits[base / 32 + 1]
                    } else {
                        0
                    };
                    if w0 | w1 == 0 {
                        continue;
                    }
                    let mut tl = tile_of(
                        &sm.ski,
                        &sm.sksb,
                        &sm.svt,
                        bhi * npad + base,
                        bhi * HD * npad + vt_at(base / BLK, 0),
                    );
                    for p in 0..BLK {
                        let wd = if p < 32 { w0 } else { w1 };
                        if (wd >> (p % 32)) & 1 == 0 {
                            tl.sb[p * 2] = 0.0;
                            tl.sb[p * 2 + 1] = NEG;
                        }
                    }
                    tiles.push(tl);
                }
            }
            for rloc in 0..BLK {
                let rr = qb * BLK + rloc;
                if rr >= t {
                    break;
                }
                let r0 = match ord {
                    Some(o) if q_raster => o[bhi * t + rr] as usize,
                    _ => rr,
                };
                let qrow = &c.qi[((batch * t + r0) * h + head) * HD..][..HD];
                let qsc = c.qs[(batch * t + r0) * h + head] * log2s;
                let mut o: Vec<f32> = o_part[qs_i * HD..(qs_i + 1) * HD].to_vec();
                let (mut m_r, mut l_r) = (m_part[qs_i], l_part[qs_i]);
                let mut c_r = m_r;
                for tl in &tiles {
                    let mut s = [0.0f32; BLK];
                    let mut bmax = m_r - 20.0;
                    for p in 0..BLK {
                        let dot: i32 = (0..HD)
                            .map(|d| qrow[d] as i32 * tl.k[p * HD + d] as i32)
                            .sum();
                        s[p] = (dot as f32).mul_add(qsc * tl.sb[p * 2], tl.sb[p * 2 + 1]);
                        bmax = bmax.max(s[p]);
                    }
                    let alpha = (c_r - bmax).exp2();
                    c_r = bmax;
                    m_r = m_r.max(bmax);
                    let moff = bmax - 7.994_353_4;
                    let pu: Vec<f32> = s
                        .iter()
                        .map(|&x| (x - moff).exp2().round_ties_even().clamp(0.0, 255.0))
                        .collect();
                    let li: f32 = pu.iter().sum();
                    l_r = l_r.mul_add(alpha, li);
                    for (ch, oc) in o.iter_mut().enumerate() {
                        let dsum: f32 = (0..BLK).map(|p| pu[p] * tl.v[p * HD + ch] as f32).sum();
                        *oc = oc.mul_add(alpha, dsum);
                    }
                }
                let inv = 1.0 / l_r.max(1e-30);
                let out_r = ord.map_or(rr, |o| o[bhi * t + rr] as usize);
                for ch in 0..HD {
                    out[((batch * t + out_r) * h + head) * HD + ch] =
                        round_elem(o[ch] * inv * c.vsc[bhi * HD + ch], f16);
                }
            }
        }
    }
    out
}

fn read_parts(ws: &Buf, pl: &Plan, dm: &Dims) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = dm.bh() * dm.nq;
    (
        rd_f32(ws, pl.at("mPart"), n),
        rd_f32(ws, pl.at("lPart"), n),
        rd_u16(ws, pl.at("oPart"), n * HD)
            .into_iter()
            .map(bf16_to_f32)
            .collect(),
    )
}

/// The device output against the host exact-stage port: u8 P rounding may flip where the GPU's
/// exp2 differs from the host's in the last bit, so most values match exactly and the rest
/// closely.
fn assert_exact_port(what: &str, got: &[f32], want: &[f32]) {
    let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-3);
    let exact = got.iter().zip(want).filter(|(g, w)| g == w).count();
    assert!(
        exact * 10 >= got.len() * 9,
        "{what}: only {exact} of {} outputs match the exact-stage port bit for bit",
        got.len()
    );
    assert_close(what, got, want, 2e-2 * scale, 2e-2);
}

// ---------------------------------------------------------------------------------------------
// FP64 exact attention
// ---------------------------------------------------------------------------------------------

/// softmax(q k^T scale + bias / log2 e) v in FP64 for the given (b, row) pairs, every head; keys
/// past a block's valid length are dead. Returns [rows, H, 128].
#[allow(clippy::too_many_arguments)]
fn exact_attention(
    x: &Qkv,
    dm: &Dims,
    scale: f32,
    blen: Option<&[i32]>,
    kbias: Option<&[f32]>,
    rows: &[(usize, usize)],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * dm.h * HD);
    let live = |j: usize| j % BLK < block_len(blen, j / BLK, dm.tk);
    for &(b, i) in rows {
        for hh in 0..dm.h {
            let s: Vec<f64> = (0..dm.tk)
                .map(|j| {
                    let dot: f64 = (0..HD)
                        .map(|d| {
                            x.q[x.qv.at(b, i, hh, d)] as f64 * x.k[x.kv.at(b, j, hh, d)] as f64
                        })
                        .sum();
                    dot * scale as f64
                        + kbias.map_or(0.0, |kb| kb[b * dm.tk + j] as f64 / LOG2E as f64)
                })
                .collect();
            let m = (0..dm.tk)
                .filter(|&j| live(j))
                .map(|j| s[j])
                .fold(f64::NEG_INFINITY, f64::max);
            let mut acc = vec![0.0f64; HD];
            let mut l = 0.0;
            for j in (0..dm.tk).filter(|&j| live(j)) {
                let p = (s[j] - m).exp();
                l += p;
                for (d, a) in acc.iter_mut().enumerate() {
                    *a += p * x.v[x.vv.at(b, j, hh, d)] as f64;
                }
            }
            out.extend(acc.iter().map(|a| (a / l) as f32));
        }
    }
    out
}

/// Gathers [rows, H, 128] from a [B, T, H, 128] output.
fn pick_rows(out: &[f32], dm: &Dims, rows: &[(usize, usize)]) -> Vec<f32> {
    rows.iter()
        .flat_map(|&(b, i)| {
            out[((b * dm.t + i) * dm.h) * HD..((b * dm.t + i + 1) * dm.h) * HD].to_vec()
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

/// Packed [B, S, H, 128] q / k / v where each token belongs to one of `groups` clusters per head:
/// q and k are 9.5 times the cluster's unit direction plus noise, so a query keeps nearly all its
/// softmax mass on its own cluster's keys. `block_aligned` gives every 64-token block one
/// cluster (blocks of a cluster scattered over the sequence); otherwise tokens of the clusters
/// interleave pseudo-randomly, so every raster block mixes them.
fn clustered(
    rng: &mut Rng,
    b: usize,
    s: usize,
    h: usize,
    groups: usize,
    block_aligned: bool,
    f16: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = b * s * h * HD;
    let (mut q, mut k) = (vec![0.0f32; n], vec![0.0f32; n]);
    let v: Vec<f32> = (0..n).map(|_| round_elem(rng.f32(1.0), f16)).collect();
    let dirs: Vec<Vec<f32>> = (0..b * h * groups)
        .map(|_| {
            let u = rng.vec(HD, 1.0);
            let nrm = u.iter().map(|x| x * x).sum::<f32>().sqrt();
            u.iter().map(|x| x / nrm).collect()
        })
        .collect();
    let vw = View::packed(s, h);
    for bi in 0..b {
        for t in 0..s {
            for hh in 0..h {
                let g = if block_aligned {
                    (t / BLK) * 3 % groups
                } else {
                    ((t as u64).wrapping_mul(2_654_435_761) >> 7) as usize % groups
                };
                let u = &dirs[(bi * h + hh) * groups + g];
                for d in 0..HD {
                    let i = vw.at(bi, t, hh, d);
                    q[i] = round_elem(9.5 * u[d] + rng.f32(0.35), f16);
                    k[i] = round_elem(9.5 * u[d] + rng.f32(0.35), f16);
                }
            }
        }
    }
    (q, k, v)
}

/// The top-k block count the runtime asks for at `permille` of the non-sink key blocks.
fn topk_count(ntb: usize, sink_blocks: usize, permille: u32) -> i32 {
    let rem = ntb.saturating_sub(sink_blocks);
    if rem == 0 {
        0
    } else {
        ((rem as f32 * permille as f32 * 0.001).round() as i32).max(1)
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

struct StageCase {
    f16: bool,
    b: usize,
    t: usize,
    tk: usize,
    h: usize,
    /// Q, K and V interleaved in one buffer of padded rows, output into a padded row.
    strided: bool,
    blen: Option<Vec<i32>>,
    kbias: bool,
    q_offset: i32,
    sinks: (i32, i32, i32, i32),
    tail: i32,
    topk: i32,
    tau: f32,
}

#[test]
fn sol_preprocess_route_and_exact_stages_match_host_ports() {
    let Some(gpu) = Gpu::open() else { return };
    let cases = [
        // Batch and head strides, ragged key and query tails, a sink key block, threshold routing.
        StageCase {
            f16: false,
            b: 2,
            t: 200,
            tk: 200,
            h: 3,
            strided: true,
            blen: None,
            kbias: false,
            q_offset: 0,
            sinks: (0, 1, 0, 0),
            tail: 1,
            topk: -1,
            tau: 0.5,
        },
        // FP16, more keys than queries with a query offset (shifted diagonal band), a key bias,
        // a dense first query block, top-k routing and no tail.
        StageCase {
            f16: true,
            b: 1,
            t: 130,
            tk: 333,
            h: 2,
            strided: false,
            blen: None,
            kbias: true,
            q_offset: 100,
            sinks: (1, 2, 0, 1),
            tail: 0,
            topk: 2,
            tau: 1.0,
        },
        // Per-block valid lengths (zero-padded tiles), top-k with a pooled tail.
        StageCase {
            f16: false,
            b: 1,
            t: 300,
            tk: 300,
            h: 2,
            strided: true,
            blen: Some(vec![64, 40, 64, 10, 1]),
            kbias: false,
            q_offset: 0,
            sinks: (0, 1, 0, 0),
            tail: 1,
            topk: 1,
            tau: 1.0,
        },
    ];
    let mut rng = Rng::new(7);
    for (ci, c) in cases.iter().enumerate() {
        let what = format!("case {ci}");
        let dm = Dims::new(c.b, c.t, c.tk, c.h);
        let pl = Plan::new(c.b, c.t, c.tk, c.h);
        // Interleaved rows [q heads | k heads | v heads | pad] when strided (needs t == tk).
        let (q, k, v, qv, kv, vv, n_in);
        if c.strided {
            assert_eq!(c.t, c.tk);
            let row = 3 * c.h * HD + 24;
            let sb = c.t * row + 40;
            n_in = c.b * sb;
            let all = (0..n_in)
                .map(|_| round_elem(rng.f32(2.0), c.f16))
                .collect::<Vec<_>>();
            q = all.clone();
            k = all.clone();
            v = all;
            qv = View {
                base: 0,
                sb,
                st: row,
                sh: HD,
            };
            kv = View {
                base: c.h * HD,
                sb,
                st: row,
                sh: HD,
            };
            vv = View {
                base: 2 * c.h * HD,
                sb,
                st: row,
                sh: HD,
            };
        } else {
            q = (0..c.b * c.t * c.h * HD)
                .map(|_| round_elem(rng.f32(2.0), c.f16))
                .collect();
            k = (0..c.b * c.tk * c.h * HD)
                .map(|_| round_elem(rng.f32(2.0), c.f16))
                .collect();
            v = (0..c.b * c.tk * c.h * HD)
                .map(|_| round_elem(rng.f32(2.0), c.f16))
                .collect();
            qv = View::packed(c.t, c.h);
            kv = View::packed(c.tk, c.h);
            vv = View::packed(c.tk, c.h);
            n_in = 0;
        }
        let _ = n_in;
        let kbias: Option<Vec<f32>> = c
            .kbias
            .then(|| (0..c.b * c.tk).map(|_| rng.f32(1.5)).collect());
        let (qb_, kb_, vb_) = if c.strided {
            let all = upload(&gpu, &q, c.f16);
            (all, None, None)
        } else {
            (
                upload(&gpu, &q, c.f16),
                Some(upload(&gpu, &k, c.f16)),
                Some(upload(&gpu, &v, c.f16)),
            )
        };
        let (qp, kp, vp) = match (&kb_, &vb_) {
            (Some(kb), Some(vb)) => (qb_.ptr(), kb.ptr(), vb.ptr()),
            _ => (qb_.ptr(), qb_.at(c.h * HD * 2), qb_.at(2 * c.h * HD * 2)),
        };
        let bias_buf = kbias.as_ref().map(|kb| gpu.f32s(kb));
        let blen_buf = c.blen.as_ref().map(|bl| gpu.i32s(bl));
        // Output rows padded to (H * 128 + 16) elements, sentinel-filled.
        let orow = c.h * HD + 16;
        let out = gpu.u16s(&vec![0x7fc1u16; c.b * c.t * orow]);
        let ws = gpu.zeros(pl.at("total"));
        let scale = 1.0 / (HD as f32).sqrt();
        let log2s = scale * 1.442_695_f32;
        let (ss, se, sqs, sqe) = c.sinks;
        unsafe {
            kernels::launch_sol_attn_strided(
                qp,
                kp,
                vp,
                out.ptr(),
                ws.ptr(),
                c.b as i32,
                c.t as i32,
                c.tk as i32,
                c.h as i32,
                HD as i32,
                if c.f16 { 1 } else { 2 },
                c.tau,
                scale,
                bias_buf
                    .as_ref()
                    .map_or(null(), |b| b.ptr() as *const c_void),
                blen_buf
                    .as_ref()
                    .map_or(null(), |b| b.ptr() as *const c_void),
                c.tail,
                ss,
                se,
                sqs,
                sqe,
                c.q_offset,
                qv.sb as i64,
                qv.st as i64,
                qv.sh as i64,
                kv.sb as i64,
                kv.st as i64,
                kv.sh as i64,
                vv.sb as i64,
                vv.st as i64,
                vv.sh as i64,
                (c.t * orow) as i64,
                orow as i64,
                HD as i64,
                0,
                gpu.stream(),
                null(),
                c.topk,
            );
        }
        gpu.sync();
        let x = Qkv {
            q: &q,
            qv,
            k: &k,
            kv,
            v: &v,
            vv,
        };
        let host = host_preprocess(
            &dm,
            &x,
            &PrepCfg {
                blen: c.blen.as_deref(),
                kbias: kbias.as_deref(),
                ord: None,
                tau: c.tau,
                log2s,
            },
        );
        let dev = read_carriers(&ws, &pl, &dm);
        let mut host = host;
        if c.topk >= 0 {
            // top-k replaces the tau thresholds; assert_route checks the top-k ones
            host.thr = dev.thr.clone();
        }
        assert_carriers(&what, &dev, &host);

        let rc = RouteCfg {
            sink_s: ss,
            sink_e: se,
            sink_qs: sqs,
            sink_qe: sqe,
            diag_lo: c.q_offset / BLK as i32 - 1,
            diag_span: 2 + i32::from(c.q_offset % BLK as i32 != 0),
            tail: c.tail,
            topk: c.topk,
            log2s,
            blen: c.blen.as_deref(),
        };
        let route = host_route(&dm, &dev, &rc);
        assert_route(&what, &ws, &pl, &dm, &route, true);

        let lists = read_lists(&ws, &pl, &dm);
        let (m, l, o) = read_parts(&ws, &pl, &dm);
        let want = host_exact(
            &dm,
            &dev,
            &lists,
            (&m, &l, &o),
            None,
            false,
            None,
            log2s,
            c.f16,
            None,
        );
        let raw = read_elem(&out, c.b * c.t * orow, c.f16);
        let mut got = vec![0.0f32; c.b * c.t * c.h * HD];
        for r in 0..c.b * c.t {
            got[r * c.h * HD..(r + 1) * c.h * HD]
                .copy_from_slice(&raw[r * orow..r * orow + c.h * HD]);
            let pad = &out.read_u16(c.b * c.t * orow)[r * orow + c.h * HD..(r + 1) * orow];
            assert!(
                pad.iter().all(|&u| u == 0x7fc1),
                "{what}: output row padding overwritten"
            );
        }
        assert_exact_port(&what, &got, &want);
    }
}

#[test]
fn sol_packed_entry_matches_strided_entry() {
    let Some(gpu) = Gpu::open() else { return };
    let (b, t, h) = (2usize, 190usize, 2usize);
    let mut rng = Rng::new(11);
    let n = b * t * h * HD;
    let (q, k, v) = (
        rng.vec_bf16(n, 2.0),
        rng.vec_bf16(n, 2.0),
        rng.vec_bf16(n, 2.0),
    );
    let pl = Plan::new(b, t, t, h);
    let run = |strided: bool| -> Vec<u16> {
        let (qb, kb, vb) = (
            gpu.u16s(&bf16s(&q)),
            gpu.u16s(&bf16s(&k)),
            gpu.u16s(&bf16s(&v)),
        );
        let ws = gpu.zeros(pl.at("total"));
        let pv = View::packed(t, h);
        // Strided: output heads written into the second half of [B, T, 2 H, 128] rows.
        let (out, os) = if strided {
            (
                gpu.zeros(b * t * 2 * h * HD * 2),
                (t * 2 * h * HD, 2 * h * HD),
            )
        } else {
            (gpu.zeros(n * 2), (t * h * HD, h * HD))
        };
        let o_ptr = if strided {
            out.at(h * HD * 2)
        } else {
            out.ptr()
        };
        unsafe {
            if strided {
                kernels::launch_sol_attn_strided(
                    qb.ptr(),
                    kb.ptr(),
                    vb.ptr(),
                    o_ptr,
                    ws.ptr(),
                    b as i32,
                    t as i32,
                    t as i32,
                    h as i32,
                    HD as i32,
                    2,
                    0.7,
                    0.088,
                    null(),
                    null(),
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    os.0 as i64,
                    os.1 as i64,
                    HD as i64,
                    0,
                    gpu.stream(),
                    null(),
                    1,
                );
            } else {
                kernels::launch_sol_attn(
                    qb.ptr(),
                    kb.ptr(),
                    vb.ptr(),
                    o_ptr,
                    ws.ptr(),
                    b as i32,
                    t as i32,
                    t as i32,
                    h as i32,
                    HD as i32,
                    2,
                    0.7,
                    0.088,
                    null(),
                    null(),
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    pv.sb as i64,
                    pv.st as i64,
                    pv.sh as i64,
                    0,
                    gpu.stream(),
                    null(),
                    1,
                );
            }
        }
        gpu.sync();
        if strided {
            let all = out.read_u16(b * t * 2 * h * HD);
            (0..b * t)
                .flat_map(|r| {
                    assert!(all[r * 2 * h * HD..r * 2 * h * HD + h * HD]
                        .iter()
                        .all(|&u| u == 0));
                    all[r * 2 * h * HD + h * HD..(r + 1) * 2 * h * HD].to_vec()
                })
                .collect()
        } else {
            out.read_u16(n)
        }
    };
    let packed = run(false);
    let strided = run(true);
    assert!(packed.iter().any(|&u| u != 0));
    assert_eq!(
        packed, strided,
        "launch_sol_attn and launch_sol_attn_strided disagree"
    );
}

#[test]
fn sol_sparse_top25_reaches_cosine_on_block_aligned_clusters() {
    let Some(gpu) = Gpu::open() else { return };
    let (b, s, h) = (1usize, 1500usize, 2usize);
    for f16 in [false, true] {
        let mut rng = Rng::new(31 + f16 as u64);
        let (q, k, v) = clustered(&mut rng, b, s, h, 4, true, f16);
        let dm = Dims::new(b, s, s, h);
        let pl = Plan::new(b, s, s, h);
        let (qb, kb, vb) = (
            upload(&gpu, &q, f16),
            upload(&gpu, &k, f16),
            upload(&gpu, &v, f16),
        );
        let out = gpu.zeros(q.len() * 2);
        let ws = gpu.zeros(pl.at("total"));
        let pv = View::packed(s, h);
        let topk = topk_count(dm.ntb, 0, 250);
        let scale = 1.0 / (HD as f32).sqrt();
        unsafe {
            kernels::launch_sol_attn(
                qb.ptr(),
                kb.ptr(),
                vb.ptr(),
                out.ptr(),
                ws.ptr(),
                b as i32,
                s as i32,
                s as i32,
                h as i32,
                HD as i32,
                if f16 { 1 } else { 2 },
                1.0,
                scale,
                null(),
                null(),
                1,
                0,
                0,
                0,
                0,
                0,
                pv.sb as i64,
                pv.st as i64,
                pv.sh as i64,
                pv.sb as i64,
                pv.st as i64,
                pv.sh as i64,
                pv.sb as i64,
                pv.st as i64,
                pv.sh as i64,
                0,
                gpu.stream(),
                null(),
                topk,
            );
        }
        gpu.sync();
        let got = read_elem(&out, q.len(), f16);
        let rows: Vec<(usize, usize)> = (0..s).step_by(3).map(|i| (0, i)).collect();
        let x = Qkv {
            q: &q,
            qv: pv,
            k: &k,
            kv: pv,
            v: &v,
            vv: pv,
        };
        let want = exact_attention(&x, &dm, scale, None, None, &rows);
        let cos = cosine(&pick_rows(&got, &dm, &rows), &want);
        eprintln!("sol_sparse top-25% f16={f16}: cosine {cos:.6}");
        assert!(cos >= 0.995, "sol_sparse top-25% cosine {cos} (f16 {f16})");
    }
}

// ---------------------------------------------------------------------------------------------
// Host port: Spark-Reblock row order and the summary keys
// ---------------------------------------------------------------------------------------------

fn inv_sqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

/// Power iteration on a 16 x 16 covariance held one row per lane, with the lanes' xor-butterfly
/// norm; returns the direction.
fn power_iter16(cv: &[[f32; 16]; 16]) -> [f32; 16] {
    let mut v = [0.0f32; 16];
    for (l, row) in cv.iter().enumerate() {
        v[l] = row.iter().fold(0.0, |a, &x| a + x);
    }
    for _ in 0..16 {
        let mut nv = [0.0f32; 16];
        for l in 0..16 {
            nv[l] = (0..16).fold(0.0f32, |a, e| cv[l][e].mul_add(v[e], a));
        }
        let nrm = butterfly(nv.iter().map(|x| x * x).collect(), &[1, 2, 4, 8]);
        for l in 0..16 {
            v[l] = nv[l] * inv_sqrt(nrm[l].max(1e-30));
        }
    }
    v
}

/// The per-head row order of Spark-Reblock: [B*H, T] source row per position.
fn host_reblock(x: &Qkv, dm: &Dims, sink_tok: usize) -> Vec<i32> {
    let (t, h) = (dm.t, dm.h);
    let n = t - sink_tok;
    let mut ord = vec![0i32; dm.bh() * t];
    for bhi in 0..dm.bh() {
        let (batch, head) = (bhi / h, bhi % h);
        let o = &mut ord[bhi * t..(bhi + 1) * t];
        if n <= BLK {
            for (i, v) in o.iter_mut().enumerate() {
                *v = i as i32;
            }
            continue;
        }
        let qa = |r: usize, d: usize| x.q[x.qv.at(batch, r, head, d)];
        let ka = |r: usize, d: usize| x.k[x.kv.at(batch, r, head, d)];
        // mean q and k over the sampled tokens
        let chunks = n.div_ceil(64).min(16);
        let step = if n > 1024 { n / 1024 } else { 1 };
        let inv_n = 1.0 / n.div_ceil(step) as f32;
        let (mut mq, mut mk) = (vec![0.0f32; HD], vec![0.0f32; HD]);
        for d in 0..HD {
            for ch in 0..chunks {
                let (mut sq, mut sk, mut c) = (0.0f32, 0.0f32, 0);
                let mut i = ch * step;
                while i < n {
                    sq += qa(sink_tok + i, d);
                    sk += ka(sink_tok + i, d);
                    c += 1;
                    i += chunks * step;
                }
                if c > 0 {
                    mq[d] = sq.mul_add(inv_n, mq[d]);
                    mk[d] = sk.mul_add(inv_n, mk[d]);
                }
            }
        }
        // 16 directions
        let mut dirs = vec![[0.0f32; HD]; 16];
        for (dir, dv) in dirs.iter_mut().enumerate() {
            let seg_len = (n / 16).max(1);
            let seg_start = (dir * seg_len).min(n.saturating_sub(1));
            let samples = n.min(32);
            let stride = 16.max((n / samples.max(1)) & !15);
            let mut acc = [0.0f32; HD];
            for (d, a) in acc.iter_mut().enumerate() {
                for s in 0..samples {
                    let i = (seg_start + dir + s * stride) % n;
                    let dq = qa(sink_tok + i, d) - mq[d];
                    let dk = ka(sink_tok + i, d) - mk[d];
                    let w = if s & 1 != 0 { 0.75f32 } else { 1.25 };
                    *a = w.mul_add(0.5f32.mul_add(dq, dk), *a);
                }
            }
            let sq: Vec<f32> = acc.iter().map(|a| a * a).collect();
            let nrm2 = tree_sum128(&sq);
            for d in 0..HD {
                dv[d] = acc[d] * inv_sqrt(nrm2.max(1e-20));
                if nrm2 < 1e-18 {
                    let j = d >> 4;
                    dv[d] = if d & 15 == dir {
                        if ((dir & 7) & j).count_ones() & 1 != 0 {
                            -0.353_553_4
                        } else {
                            0.353_553_4
                        }
                    } else {
                        0.0
                    };
                }
            }
        }
        // features: bf16 unit rows of 16 projections
        let mut feat = vec![[0.0f32; 16]; n];
        for (i, fr) in feat.iter_mut().enumerate() {
            let r = sink_tok + i;
            let mut nq = vec![0.0f32; 32];
            let mut nk = vec![0.0f32; 32];
            let mut dq = vec![[0.0f32; 4]; 32];
            let mut dk = vec![[0.0f32; 4]; 32];
            for l in 0..32 {
                for m in 0..4 {
                    let c = l * 4 + m;
                    dq[l][m] = qa(r, c) - mq[c];
                    dk[l][m] = ka(r, c) - mk[c];
                    nq[l] = dq[l][m].mul_add(dq[l][m], nq[l]);
                    nk[l] = dk[l][m].mul_add(dk[l][m], nk[l]);
                }
            }
            let nq = butterfly(nq, &[16, 8, 4, 2, 1])[0];
            let nk = butterfly(nk, &[16, 8, 4, 2, 1])[0];
            let (iq, ik) = (inv_sqrt(nq.max(1e-12)), inv_sqrt(nk.max(1e-12)));
            let mut proj = [0.0f32; 16];
            for (f, pf) in proj.iter_mut().enumerate() {
                let lanes: Vec<f32> = (0..32)
                    .map(|l| {
                        let u: Vec<f32> = (0..4)
                            .map(|m| (0.5 * dq[l][m]).mul_add(iq, dk[l][m] * ik))
                            .collect();
                        let dr = &dirs[f][l * 4..l * 4 + 4];
                        u[3].mul_add(
                            dr[3],
                            u[2].mul_add(dr[2], u[1].mul_add(dr[1], u[0] * dr[0])),
                        )
                    })
                    .collect();
                *pf = butterfly(lanes, &[16, 8, 4, 2, 1])[0];
            }
            let mut sq: Vec<f32> = proj.iter().map(|p| p * p).collect();
            sq.extend(std::iter::repeat_n(0.0, 16));
            let fnrm = butterfly(sq, &[8, 4, 2, 1])[0];
            for f in 0..16 {
                fr[f] = rb(proj[f] * inv_sqrt(fnrm.max(1e-24)));
            }
        }
        // coarse windows: stable split of each window at the median of its top direction
        let mut perm: Vec<usize> = (0..n).collect();
        let mut w0 = 1024;
        while w0 < n {
            w0 <<= 1;
        }
        let mut win = w0;
        while win > 1024 {
            let mut next = perm.clone();
            for p0 in (0..n).step_by(win) {
                let cnt = (n - p0).min(win);
                let half = win / 2;
                if cnt <= half {
                    continue;
                }
                let src = &perm[p0..p0 + cnt];
                let sample_step = if cnt > 512 { cnt / 512 } else { 1 };
                let sample_cnt = 512.min(cnt / sample_step);
                let mut cov = [[0.0f32; 16]; 16];
                let mut sum = [0.0f32; 16];
                for j in 0..sample_cnt {
                    let fv = &feat[src[j * sample_step]];
                    for r in 0..16 {
                        for c in 0..16 {
                            cov[r][c] = fv[r].mul_add(fv[c], cov[r][c]);
                        }
                    }
                    for c in 0..16 {
                        sum[c] += fv[c];
                    }
                }
                let mut cv = [[0.0f32; 16]; 16];
                for l in 0..16 {
                    let md = sum[l] / sample_cnt.max(1) as f32;
                    for e in 0..16 {
                        cv[l][e] = (-md).mul_add(sum[e], cov[l][e]);
                    }
                }
                let v = power_iter16(&cv);
                let bins: Vec<usize> = src
                    .iter()
                    .map(|&id| {
                        let dot = (0..16).fold(0.0f32, |a, d| feat[id][d].mul_add(v[d], a));
                        (((dot + 1.0) * 511.5).round_ties_even() as i32).clamp(0, 1023) as usize
                    })
                    .collect();
                let mut hist = [0usize; 1024];
                for &b in &bins {
                    hist[b] += 1;
                }
                let mut cur = 0;
                let mut split = 1023;
                for (b, &hb) in hist.iter().enumerate() {
                    if cur + hb >= half {
                        split = b;
                        break;
                    }
                    cur += hb;
                }
                let (left_base, need_left) = (cur, half - cur);
                // left: bins below the split, then the split bin's first need_left rows; right: the
                // split bin's other rows, then bins above
                let mut left: Vec<usize> = vec![];
                let mut right: Vec<usize> = vec![];
                let mut seen = 0;
                let mut lo: Vec<Vec<usize>> = vec![vec![]; 1024];
                for (i, &b) in bins.iter().enumerate() {
                    if b == split {
                        if seen < need_left {
                            left.push(src[i]);
                        } else {
                            right.push(src[i]);
                        }
                        seen += 1;
                    } else {
                        lo[b].push(src[i]);
                    }
                }
                let below: Vec<usize> = (0..split).flat_map(|b| lo[b].clone()).collect();
                let above: Vec<usize> = (split + 1..1024).flat_map(|b| lo[b].clone()).collect();
                assert_eq!(below.len(), left_base);
                let dst = &mut next[p0..p0 + cnt];
                let mut k = 0;
                for &id in below.iter().chain(&left) {
                    dst[k] = id;
                    k += 1;
                }
                let mut k = half;
                for &id in right.iter().chain(&above) {
                    dst[k] = id;
                    k += 1;
                }
            }
            perm = next;
            win >>= 1;
        }
        // leaves: 1024-slot nodes sorted along their windows' top directions, four levels
        for p0 in (0..n).step_by(1024) {
            let m = (n - p0).min(1024);
            if m <= BLK {
                continue;
            }
            let ids: Vec<usize> = perm[p0..p0 + m].to_vec();
            let mut sf = vec![[0i8; 16]; 1024];
            for (j, &id) in ids.iter().enumerate() {
                for d in 0..16 {
                    sf[j][d] = (feat[id][d].clamp(-1.0, 1.0) * 127.0).round_ties_even() as i8;
                }
            }
            let mut key: Vec<u32> = (0..1024)
                .map(|j| if j < m { j as u32 } else { u32::MAX })
                .collect();
            let (mut w, mut sh) = (1024usize, 10u32);
            while w > BLK {
                let mut sv = vec![[0.0f32; 16]; 8];
                for (wn, svw) in sv.iter_mut().enumerate().take(1024 / w) {
                    let a = wn * w;
                    let cntw = m as i64 - a as i64;
                    let cntw = cntw.min(w as i64);
                    if cntw <= BLK as i64 {
                        continue;
                    }
                    let mut g = [[0i32; 16]; 16];
                    let mut colsum = [0i32; 16];
                    for i in a..a + cntw as usize {
                        let fx = &sf[(key[i] & 1023) as usize];
                        for d in 0..16 {
                            colsum[d] += fx[d] as i32;
                            for e in 0..16 {
                                g[d][e] += fx[d] as i32 * fx[e] as i32;
                            }
                        }
                    }
                    let mut cv = [[0.0f32; 16]; 16];
                    for d in 0..16 {
                        let md = colsum[d] as f32 / cntw as f32;
                        for e in 0..16 {
                            cv[d][e] = (-md).mul_add(colsum[e] as f32, g[d][e] as f32)
                                * (1.0 / (127.0 * 127.0));
                        }
                    }
                    *svw = power_iter16(&cv);
                }
                for p in 0..m {
                    let wi = p >> sh;
                    let slot = key[p] & 1023;
                    let mut dot = 0.0f32;
                    if (m as i64 - (wi * w) as i64).min(w as i64) > BLK as i64 {
                        for d in 0..16 {
                            dot = (sf[slot as usize][d] as f32).mul_add(sv[wi][d], dot);
                        }
                    }
                    let q = ((dot * (32000.0f32 / 127.0)).round_ties_even() as i32 + 32768)
                        .clamp(0, 65535) as u32;
                    key[p] = (q << 10) | slot;
                }
                let mut k = 2;
                while k <= w {
                    let mut j = k >> 1;
                    while j > 0 {
                        for tt in 0..512usize {
                            let lo = ((tt & !(j - 1)) << 1) | (tt & (j - 1));
                            let hi = lo | j;
                            let (x0, y0) = (key[lo], key[hi]);
                            if (x0 > y0) == (k == w || lo & k == 0) {
                                key[lo] = y0;
                                key[hi] = x0;
                            }
                        }
                        j >>= 1;
                    }
                    k <<= 1;
                }
                w >>= 1;
                sh -= 1;
            }
            for p in 0..m {
                perm[p0 + p] = ids[(key[p] & 1023) as usize];
            }
        }
        for (pos, v) in o.iter_mut().enumerate() {
            *v = if pos < sink_tok {
                pos as i32
            } else {
                (sink_tok + perm[pos - sink_tok]) as i32
            };
        }
    }
    ord
}

/// The summary keys of every key block from the carriers: rows [B*H, NPAD, 128], (scale, log2
/// mass) pairs and V^T [B*H][group][128][64].
fn host_summary(dm: &Dims, c: &Carriers, log2s: f32) -> (Vec<i8>, Vec<f32>, Vec<i8>) {
    let Dims {
        t,
        tp,
        ntb,
        npad,
        nq,
        ..
    } = *dm;
    let bh = dm.bh();
    let mut ski = vec![0i8; bh * npad * HD];
    let mut sksb = vec![0.0f32; bh * npad * 2];
    let mut svt = vec![0i8; bh * HD * npad];
    for bhi in 0..bh {
        let a: Vec<f32> = (0..HD)
            .map(|d| {
                let s = (0..nq).fold(0.0f32, |acc, n| {
                    c.qmean[(bhi * nq + n) * HD + d].mul_add(BLK.min(t - n * BLK) as f32, acc)
                });
                s / t as f32
            })
            .collect();
        for n in 0..npad {
            if n >= ntb {
                sksb[(bhi * npad + n) * 2 + 1] = NEG;
                continue;
            }
            let len = BLK.min(t - n * BLK);
            let row0 = bhi * tp + n * BLK;
            let mut sw = [0.0f32; BLK];
            for p in 0..BLK {
                let lanes: Vec<f32> = (0..32)
                    .map(|l| {
                        (0..4).fold(0.0f32, |acc, i| {
                            let ch = l + 32 * i;
                            a[ch].mul_add(c.ki[(row0 + p) * HD + perm_d(ch)] as f32, acc)
                        })
                    })
                    .collect();
                let dot = butterfly(lanes, &[16, 8, 4, 2, 1])[0];
                sw[perm_key(p)] = dot * c.ksb[(row0 + p) * 2] * log2s;
            }
            let m = sw[..len].iter().fold(NEG, |x, &y| x.max(y));
            let mut den = 0.0f32;
            for (j, w) in sw.iter_mut().enumerate() {
                *w = if j < len { (*w - m).exp2() } else { 0.0 };
                den += *w;
            }
            let mut sk = [0.0f32; HD];
            let mut sv = [0.0f32; HD];
            for d in 0..HD {
                let cd = perm_d(d);
                sk[d] = (0..BLK).fold(0.0f32, |acc, p| {
                    (sw[perm_key(p)] * c.ksb[(row0 + p) * 2])
                        .mul_add(c.ki[(row0 + p) * HD + cd] as f32, acc)
                }) / den;
                let vb = bhi * HD * tp + vt_at(n, d);
                sv[d] = (0..BLK).fold(0.0f32, |acc, j| {
                    sw[j].mul_add(c.vt[vb + perm_d(j)] as f32, acc)
                }) / den;
            }
            let prod: Vec<f32> = (0..HD).map(|d| a[d] * sk[d]).collect();
            let adot = tree_sum128(&prod);
            let sc = (sk.iter().fold(0.0f32, |x, v| x.max(v.abs())) / 127.0).max(1e-12);
            for d in 0..HD {
                ski[(bhi * npad + n) * HD + perm_d(d)] = q8(sk[d], 1.0 / sc);
                svt[bhi * HD * npad + vt_at(n >> 6, d) + perm_d(perm_key(n & 63))] = q8(sv[d], 1.0);
            }
            sksb[(bhi * npad + n) * 2] = sc;
            sksb[(bhi * npad + n) * 2 + 1] = (-adot).mul_add(log2s, m + den.log2());
        }
    }
    (ski, sksb, svt)
}

/// Counts bytes that differ, asserting none differs by more than one step.
fn near_bytes(what: &str, got: &[i8], want: &[i8]) -> usize {
    assert_eq!(got.len(), want.len());
    let mut n = 0;
    for i in 0..got.len() {
        let d = (got[i] as i32 - want[i] as i32).abs();
        assert!(d <= 1, "{what}[{i}] got {}, want {}", got[i], want[i]);
        n += (d != 0) as usize;
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn run_spark(
    gpu: &Gpu,
    qb: &Buf,
    kb: &Buf,
    vb: &Buf,
    out: &Buf,
    ws: &Buf,
    dm: &Dims,
    f16: bool,
    sink_blocks: i32,
    topk: i32,
    reblock: bool,
    reweight: bool,
) {
    let pv = View::packed(dm.t, dm.h);
    unsafe {
        kernels::launch_spark_attn_strided(
            qb.ptr(),
            kb.ptr(),
            vb.ptr(),
            out.ptr(),
            ws.ptr(),
            dm.b as i32,
            dm.t as i32,
            dm.h as i32,
            HD as i32,
            if f16 { 1 } else { 2 },
            1.0,
            1.0 / (HD as f32).sqrt(),
            sink_blocks,
            topk,
            reblock as i32,
            reweight as i32,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            gpu.stream(),
        );
    }
    gpu.sync();
}

#[test]
fn spark_sparse_stages_match_host_ports_and_top25_reaches_cosine() {
    let Some(gpu) = Gpu::open() else { return };
    // 2100 tokens: a coarse split (2048-slot window) above the 1024-slot leaves, a ragged last
    // block, 8 clusters (12.5% of the keys each) interleaved token by token so raster blocks mix
    // all of them.
    let (b, s, h) = (1usize, 2100usize, 2usize);
    let dm = Dims::new(b, s, s, h);
    let pl = Plan::new(b, s, s, h);
    let ws_bytes = unsafe { kernels::spark_attn_workspace_bytes(b as i32, s as i32, h as i32) };
    let ord_off = pl.at("total");
    assert!(ord_off + dm.bh() * s * 4 <= ws_bytes);
    let scale = 1.0 / (HD as f32).sqrt();
    let log2s = scale * 1.442_695_f32;
    let pv = View::packed(s, h);
    let rows: Vec<(usize, usize)> = (0..s).step_by(5).map(|i| (0, i)).collect();
    for (f16, sink_blocks, reblock, reweight) in [
        (false, 0, true, true),
        (true, 1, true, true),
        (false, 0, true, false),
        (false, 1, false, true),
        (false, 0, false, false),
    ] {
        let what = format!("f16 {f16} sinks {sink_blocks} reblock {reblock} reweight {reweight}");
        let mut rng = Rng::new(41 + f16 as u64);
        let (q, k, v) = clustered(&mut rng, b, s, h, 8, false, f16);
        let (qb, kb, vb) = (
            upload(&gpu, &q, f16),
            upload(&gpu, &k, f16),
            upload(&gpu, &v, f16),
        );
        let out = gpu.zeros(q.len() * 2);
        let ws = gpu.zeros(ws_bytes);
        let topk = topk_count(dm.ntb, sink_blocks as usize, 250);
        run_spark(
            &gpu,
            &qb,
            &kb,
            &vb,
            &out,
            &ws,
            &dm,
            f16,
            sink_blocks,
            topk,
            reblock,
            reweight,
        );
        let got = read_elem(&out, q.len(), f16);
        let x = Qkv {
            q: &q,
            qv: pv,
            k: &k,
            kv: pv,
            v: &v,
            vv: pv,
        };
        let sink_tok = (sink_blocks as usize * BLK).min(s);
        let ordered = reblock || reweight;

        // row order
        let ord: Option<Vec<i32>> = ordered.then(|| rd_i32(&ws, ord_off, dm.bh() * s));
        if let Some(ord) = &ord {
            let want = if reblock {
                host_reblock(&x, &dm, sink_tok)
            } else {
                (0..dm.bh()).flat_map(|_| 0..s as i32).collect()
            };
            let same = ord.iter().zip(&want).filter(|(a, b)| a == b).count();
            assert_eq!(
                same,
                want.len(),
                "{what}: row order differs at {} of {} positions",
                want.len() - same,
                want.len()
            );
        }

        // carriers, routed lists and the unrouted-block bits, the summary keys
        let host = host_preprocess(
            &dm,
            &x,
            &PrepCfg {
                blen: None,
                kbias: None,
                ord: ord.as_deref(),
                tau: 1.0,
                log2s,
            },
        );
        let mut dev = read_carriers(&ws, &pl, &dm);
        let mut host = host;
        host.thr = dev.thr.clone();
        assert_carriers(&what, &dev, &host);
        let rc = RouteCfg {
            sink_s: 0,
            sink_e: sink_blocks,
            sink_qs: 0,
            sink_qe: sink_blocks,
            diag_lo: if ordered { 0 } else { -1 },
            diag_span: if ordered { 0 } else { 2 },
            tail: if reweight { 2 } else { 1 },
            topk,
            log2s,
            blen: None,
        };
        let route = host_route(&dm, &dev, &rc);
        assert_route(&what, &ws, &pl, &dm, &route, true);
        let summary = reweight.then(|| {
            let (ski, sksb, svt) = host_summary(&dm, &dev, log2s);
            let g_ski = rd_i8(&ws, pl.at("skiP"), ski.len());
            let g_sksb = rd_f32(&ws, pl.at("sksb"), sksb.len());
            let g_svt = rd_i8(&ws, pl.at("svT"), svt.len());
            let flips = near_bytes(&format!("{what}: skiP"), &g_ski, &ski)
                + near_bytes(&format!("{what}: svT"), &g_svt, &svt);
            assert!(
                flips * 200 <= ski.len() + svt.len(),
                "{what}: {flips} summary bytes off by one"
            );
            assert_close(&format!("{what}: sksb"), &g_sksb, &sksb, 1e-3, 1e-4);
            let w = dm.ntb.div_ceil(32);
            let bits = rd_u32(&ws, pl.at("tokBits"), dm.bh() * dm.nq * w);
            let bits: Vec<Vec<u32>> = bits.chunks(w).map(|c| c.to_vec()).collect();
            assert_eq!(bits, route.bits, "{what}: unrouted-block bits");
            SummaryIn {
                ski: g_ski,
                sksb: g_sksb,
                svt: g_svt,
                bits,
            }
        });

        // exact stage
        let lists = read_lists(&ws, &pl, &dm);
        let (m, l, o) = read_parts(&ws, &pl, &dm);
        dev.thr.clear();
        let want = host_exact(
            &dm,
            &dev,
            &lists,
            (&m, &l, &o),
            ord.as_deref(),
            false,
            summary.as_ref(),
            log2s,
            f16,
            None,
        );
        assert_exact_port(&what, &got, &want);

        // against exact attention
        let exact = exact_attention(&x, &dm, scale, None, None, &rows);
        let cos = cosine(&pick_rows(&got, &dm, &rows), &exact);
        eprintln!("spark {what}: top-25% cosine {cos:.6}");
        if reblock && reweight {
            assert!(cos >= 0.995, "{what}: spark_sparse top-25% cosine {cos}");
        }
    }
}

#[test]
fn sol_and_spark_workspaces_grow_linearly_with_sequence_length() {
    // Past 2^18 tokens a quadratic slot (one routed-list row of every key block per query block,
    // as the CUDA plan holds) would dominate: at 2^20 tokens it alone is 512 MiB per head.
    let h = 2usize;
    let mut prev: Option<(usize, usize)> = None;
    for s in [1usize << 18, 1 << 19, 1 << 20] {
        let spark = unsafe { kernels::spark_attn_workspace_bytes(1, s as i32, h as i32) };
        let pl = Plan::new(1, s, s, h);
        let sol = pl.at("total");
        let nq = s.div_ceil(BLK);
        assert!(
            pl.len("idx") < h * nq * 2 * 128,
            "routed lists at {s} tokens: {} bytes",
            pl.len("idx")
        );
        assert!(
            pl.len("tokBits") < h * nq * 4 * 128,
            "unrouted bits at {s} tokens: {} bytes",
            pl.len("tokBits")
        );
        if let Some((ps, pspark)) = prev {
            let (r_sol, r_spark) = (sol as f64 / ps as f64, spark as f64 / pspark as f64);
            assert!(
                r_sol < 2.05 && r_spark < 2.05,
                "doubling S to {s} grows sol x{r_sol:.3}, spark x{r_spark:.3}"
            );
        }
        prev = Some((sol, spark));
    }
}

// ---------------------------------------------------------------------------------------------
// Chunked producer
// ---------------------------------------------------------------------------------------------

/// Per-head RMSNorm (bf16 weight) then RoPE on one token row, rounding to bf16 between them and
/// at the end; split-half pairs (c, c + rot/2) or interleaved pairs (2c, 2c + 1).
fn host_norm_rope(
    x: &[f32],
    w: &[f32],
    fab: &[f32],
    eps: f32,
    rot: usize,
    split_half: bool,
) -> Vec<f32> {
    let lanes: Vec<f32> = (0..32)
        .map(|l| {
            let c = &x[l * 4..l * 4 + 4];
            c[3].mul_add(c[3], c[2].mul_add(c[2], c[1].mul_add(c[1], c[0] * c[0])))
        })
        .collect();
    let ss = butterfly(lanes, &[16, 8, 4, 2, 1])[0];
    let rrms = 1.0 / (ss / HD as f32 + eps).sqrt();
    let n: Vec<f32> = (0..HD).map(|c| rb(x[c] * rrms * w[c])).collect();
    (0..HD)
        .map(|c| {
            let lane = c / 4;
            let p = if split_half {
                let poff = rot >> 3;
                let c0 = lane * 4;
                let src = if c0 < rot / 2 {
                    lane + poff
                } else if c0 < rot {
                    lane - poff
                } else {
                    lane
                };
                n[src * 4 + c % 4]
            } else {
                n[c ^ 1]
            };
            if lane * 4 < rot {
                rb(fab[c * 2].mul_add(n[c], fab[c * 2 + 1] * p))
            } else {
                rb(n[c])
            }
        })
        .collect()
}

#[test]
fn sol_chunked_producer_and_core_match_host_ports() {
    let Some(gpu) = Gpu::open() else { return };
    let (t, h) = (300usize, 2usize);
    let dm = Dims::new(1, t, t, h);
    let pl = Plan::new(1, t, t, h);
    let mut rng = Rng::new(53);
    let row = 3 * h * HD;
    let qkv = rng.vec_bf16(t * row, 2.0);
    let qw: Vec<f32> = (0..HD).map(|_| rb(0.5 + rng.f32(0.5).abs())).collect();
    let kw: Vec<f32> = (0..HD).map(|_| rb(0.5 + rng.f32(0.5).abs())).collect();
    let kmean_stale: Vec<f32> = rng.vec(h * HD, 0.1);
    let vscale: Vec<f32> = (0..h * HD).map(|_| 0.02 + rng.f32(0.005).abs()).collect();
    let eps = 1e-6f32;
    let scale = 1.0 / (HD as f32).sqrt();
    let log2s = scale * 1.442_695_f32;
    for (rot, split_half) in [(96usize, true), (128, false)] {
        let what = format!("rot {rot} split_half {split_half}");
        let fab: Vec<f32> = rng.vec(t * rot * 2, 1.0);
        let qkv_b = gpu.u16s(&bf16s(&qkv));
        let (fab_b, qw_b, kw_b) = (gpu.f32s(&fab), gpu.u16s(&bf16s(&qw)), gpu.u16s(&bf16s(&kw)));
        let (km_b, vs_b) = (gpu.f32s(&kmean_stale), gpu.f32s(&vscale));
        let ws = gpu.zeros(pl.at("total"));
        let staging = gpu.zeros(pl.at("stage"));
        let out = gpu.zeros(t * h * HD * 2);
        let (kmean_next, vamax) = (gpu.zeros(h * HD * 4), gpu.zeros(h * HD * 4));
        let chunk = |t0: usize, m: usize, stage: bool| unsafe {
            kernels::sol_producer_chunk(
                ws.ptr(),
                qkv_b.at(t0 * row * 2),
                fab_b.ptr(),
                qw_b.ptr(),
                kw_b.ptr(),
                km_b.ptr(),
                vs_b.ptr(),
                null(),
                eps,
                rot as i32,
                split_half,
                t0 as i32,
                m as i32,
                1,
                t as i32,
                h as i32,
                0,
                gpu.stream(),
                if stage {
                    staging.ptr()
                } else {
                    std::ptr::null_mut()
                },
            );
        };
        unsafe { kernels::sol_producer_begin(ws.ptr(), 1, t as i32, h as i32, 0, gpu.stream()) };
        // Two chunks; the first one again into the staging buffer (k / V rows for a reorder).
        chunk(0, 128, false);
        chunk(128, t - 128, false);
        chunk(0, 128, true);
        unsafe {
            kernels::launch_sol_attn_core(
                ws.ptr(),
                out.ptr(),
                vs_b.ptr(),
                kmean_next.ptr(),
                vamax.ptr(),
                null(),
                1,
                1,
                t as i32,
                h as i32,
                0.6,
                scale,
                0,
                1,
                0,
                0,
                0,
                gpu.stream(),
                null(),
                -1,
            );
        }
        gpu.sync();

        // host: post-rope q / k (bf16), raw v, then the producer's quantization
        let tok = |i: usize, part: usize, hh: usize| &qkv[i * row + (part * h + hh) * HD..][..HD];
        let qr: Vec<Vec<Vec<f32>>> = (0..h)
            .map(|hh| {
                (0..t)
                    .map(|i| {
                        host_norm_rope(
                            tok(i, 0, hh),
                            &qw,
                            &fab[i * rot * 2..],
                            eps,
                            rot,
                            split_half,
                        )
                    })
                    .collect()
            })
            .collect();
        let kr: Vec<Vec<Vec<f32>>> = (0..h)
            .map(|hh| {
                (0..t)
                    .map(|i| {
                        host_norm_rope(
                            tok(i, 1, hh),
                            &kw,
                            &fab[i * rot * 2..],
                            eps,
                            rot,
                            split_half,
                        )
                    })
                    .collect()
            })
            .collect();
        let mut want = Carriers {
            qi: vec![0; t * h * HD],
            qs: vec![0.0; t * h],
            ki: vec![0; h * dm.tp * HD],
            ksb: vec![0.0; h * dm.tp * 2],
            vt: vec![0; h * HD * dm.tp],
            vsc: vscale.clone(),
            kci: vec![0; h * dm.npad * HD],
            kcs: vec![0.0; h * dm.npad],
            vct: vec![0; h * HD * dm.npad],
            thr: vec![0.0; h * dm.nq],
            cen8: vec![0; h * dm.nq * HD],
            cens: vec![0.0; h * dm.nq],
            qmean: vec![0.0; h * dm.nq * HD],
        };
        let mut want_kmean_next = vec![0.0f32; h * HD];
        let mut want_vamax = vec![0.0f32; h * HD];
        let mut want_rvrow = vec![0i8; h * dm.tp * HD];
        for hh in 0..h {
            let mut kc = vec![0.0f32; dm.npad * HD];
            for n in 0..dm.ntb {
                let (t0, len) = (n * BLK, BLK.min(t - n * BLK));
                let tile = |src: &Vec<Vec<f32>>| -> Vec<Vec<f32>> {
                    (0..BLK)
                        .map(|i| {
                            if i < len {
                                src[t0 + i].clone()
                            } else {
                                vec![0.0; HD]
                            }
                        })
                        .collect()
                };
                let qrow = hh * dm.nq + n;
                let mut cens = 0.0;
                let cm = host_q_tile(
                    &tile(&qr[hh]),
                    len,
                    len,
                    &mut want.qi,
                    &mut want.qs,
                    t0,
                    h,
                    hh,
                    &mut want.cen8[qrow * HD..(qrow + 1) * HD],
                    &mut cens,
                );
                want.cens[qrow] = cens;
                want.qmean[qrow * HD..(qrow + 1) * HD].copy_from_slice(&cm);
                let kt = tile(&kr[hh]);
                for d in 0..HD {
                    kc[n * HD + d] = (0..len).fold(0.0f32, |a, i| a + kt[i][d]);
                }
                let dst0 = hh * dm.tp + n * BLK;
                host_k_tile(
                    &kt,
                    len,
                    &kmean_stale[hh * HD..],
                    None,
                    &mut want.ki[dst0 * HD..(dst0 + BLK) * HD],
                    &mut want.ksb[dst0 * 2..(dst0 + BLK) * 2],
                );
                for d in 0..HD {
                    let inv = 1.0 / vscale[hh * HD + d];
                    let mut sv = 0.0f32;
                    for i in 0..BLK {
                        let x = if i < len { tok(t0 + i, 2, hh)[d] } else { 0.0 };
                        sv += x;
                        want_vamax[hh * HD + d] = want_vamax[hh * HD + d].max(x.abs());
                        want.vt[hh * HD * dm.tp + vt_at(n, d) + perm_d(i)] = q8(x, inv);
                        if n < 2 {
                            want_rvrow[(hh * dm.tp + t0 + i) * HD + d] = q8(x, inv);
                        }
                    }
                    want.vct[(hh * HD + d) * dm.npad + n] = f32_to_bf16(sv);
                }
            }
            // finish: block sums -> means, pooled statistics and quantization, thresholds
            let mut kcvar = vec![0.0f32; HD];
            let mut kmean = vec![0.0f32; HD];
            for d in 0..HD {
                let (mut total, mut tokens) = (0.0f32, 0usize);
                for n in 0..dm.ntb {
                    let len = BLK.min(t - n * BLK);
                    total += kc[n * HD + d];
                    tokens += len;
                    kc[n * HD + d] /= len as f32;
                }
                want_kmean_next[hh * HD + d] = total / tokens as f32;
                let (mut sm, mut ss) = (0.0f32, 0.0f32);
                for n in 0..dm.ntb {
                    sm += kc[n * HD + d];
                    ss = kc[n * HD + d].mul_add(kc[n * HD + d], ss);
                }
                kmean[d] = sm / dm.ntb as f32;
                kcvar[d] = (-kmean[d]).mul_add(kmean[d], ss / dm.ntb as f32).max(0.0);
            }
            for n in 0..dm.npad {
                let live = n < dm.ntb;
                let xs: Vec<f32> = (0..HD)
                    .map(|d| if live { kc[n * HD + d] - kmean[d] } else { 0.0 })
                    .collect();
                let sc = (xs.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-12);
                want.kcs[hh * dm.npad + n] = if live { sc } else { 0.0 };
                for d in 0..HD {
                    want.kci[(hh * dm.npad + n) * HD + perm_d(d)] =
                        if live { q8(xs[d], 1.0 / sc) } else { 0 };
                }
            }
            for qb in 0..dm.nq {
                let qrow = hh * dm.nq + qb;
                let prod: Vec<f32> = (0..HD)
                    .map(|d| {
                        let c = want.cen8[qrow * HD + perm_d(d)] as f32 * want.cens[qrow];
                        c * c * kcvar[d]
                    })
                    .collect();
                want.thr[qrow] = 0.6 * (tree_sum128(&prod) * log2s).mul_add(log2s, 1e-6).sqrt();
            }
        }
        let dev = read_carriers(&ws, &pl, &dm);
        assert_carriers(&what, &dev, &want);
        assert_eq!(
            kmean_next.read_f32(h * HD),
            want_kmean_next,
            "{what}: next kmean"
        );
        assert_eq!(vamax.read_f32(h * HD), want_vamax, "{what}: V |max|");
        // staged first chunk: k rows and scales as the carriers hold them, V row-major
        let rk = rd_i8(&staging, pl.at("rkiP"), h * dm.tp * HD);
        let rksb = rd_f32(&staging, pl.at("rksb"), h * dm.tp * 2);
        let rv = rd_i8(&staging, pl.at("rvRow"), h * dm.tp * HD);
        for hh in 0..h {
            let (a, b) = (hh * dm.tp * HD, (hh * dm.tp + 128) * HD);
            assert_eq!(rk[a..b], want.ki[a..b], "{what}: staged k rows");
            assert_eq!(
                rksb[a / 64..b / 64],
                want.ksb[a / 64..b / 64],
                "{what}: staged k scales"
            );
            assert_eq!(rv[a..b], want_rvrow[a..b], "{what}: staged V rows");
        }

        let rc = RouteCfg {
            sink_s: 0,
            sink_e: 1,
            sink_qs: 0,
            sink_qe: 0,
            diag_lo: -1,
            diag_span: 2,
            tail: 1,
            topk: -1,
            log2s,
            blen: None,
        };
        let route = host_route(&dm, &dev, &rc);
        assert_route(&what, &ws, &pl, &dm, &route, true);
        let lists = read_lists(&ws, &pl, &dm);
        let (m, l, o) = read_parts(&ws, &pl, &dm);
        let want_out = host_exact(
            &dm,
            &dev,
            &lists,
            (&m, &l, &o),
            None,
            false,
            None,
            log2s,
            false,
            None,
        );
        assert_exact_port(&what, &out.read_bf16(t * h * HD), &want_out);
    }
}

#[test]
fn sol_long_sequence_routes_in_several_passes() {
    let Some(gpu) = Gpu::open() else { return };
    // 9000 tokens: 141 query blocks, more than one pass of routed lists holds.
    let (s, h) = (9000usize, 1usize);
    let dm = Dims::new(1, s, s, h);
    let pl = Plan::new(1, s, s, h);
    assert!(
        pl.len("idx") < dm.nq * dm.ntb * 2,
        "the shape fits one pass"
    );
    let mut rng = Rng::new(61);
    let (q, k, v) = clustered(&mut rng, 1, s, h, 8, true, false);
    let (qb, kb, vb) = (
        gpu.u16s(&bf16s(&q)),
        gpu.u16s(&bf16s(&k)),
        gpu.u16s(&bf16s(&v)),
    );
    let out = gpu.zeros(q.len() * 2);
    let ws = gpu.zeros(pl.at("total"));
    let pv = View::packed(s, h);
    let topk = topk_count(dm.ntb, 0, 250);
    let scale = 1.0 / (HD as f32).sqrt();
    let log2s = scale * 1.442_695_f32;
    unsafe {
        kernels::launch_sol_attn(
            qb.ptr(),
            kb.ptr(),
            vb.ptr(),
            out.ptr(),
            ws.ptr(),
            1,
            s as i32,
            s as i32,
            h as i32,
            HD as i32,
            2,
            1.0,
            scale,
            null(),
            null(),
            1,
            0,
            0,
            0,
            0,
            0,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            pv.sb as i64,
            pv.st as i64,
            pv.sh as i64,
            0,
            gpu.stream(),
            null(),
            topk,
        );
    }
    gpu.sync();
    let dev = read_carriers(&ws, &pl, &dm);
    let rc = RouteCfg {
        sink_s: 0,
        sink_e: 0,
        sink_qs: 0,
        sink_qe: 0,
        diag_lo: -1,
        diag_span: 2,
        tail: 1,
        topk,
        log2s,
        blen: None,
    };
    let route = host_route(&dm, &dev, &rc);
    // every pass's counts and thresholds; the last pass's lists are still in place
    let cnt = rd_i32(&ws, pl.at("cnt"), dm.nq);
    let want_cnt: Vec<i32> = route.lists.iter().map(|l| l.len() as i32).collect();
    assert_eq!(cnt, want_cnt, "routed block counts");
    assert_eq!(
        rd_f32(&ws, pl.at("thr"), dm.nq),
        route.thr,
        "top-k thresholds"
    );
    let cq = pl.len("idx") / (dm.ntb * 2);
    let q_last = (dm.nq - 1) / cq * cq;
    let idx = rd_u16(&ws, pl.at("idx"), (dm.nq - q_last) * dm.ntb);
    for qbk in q_last..dm.nq {
        let r = (qbk - q_last) * dm.ntb;
        assert_eq!(
            &idx[r..r + cnt[qbk] as usize],
            &route.lists[qbk][..],
            "last-pass list of query block {qbk}"
        );
    }
    // outputs of query blocks in every pass against the exact-stage port
    let (m, l, o) = read_parts(&ws, &pl, &dm);
    let picks = [0usize, cq - 1, cq, 2 * cq - 1, dm.nq - 1];
    let want = host_exact(
        &dm,
        &dev,
        &route.lists,
        (&m, &l, &o),
        None,
        false,
        None,
        log2s,
        false,
        Some(&picks),
    );
    let got = out.read_bf16(q.len());
    let rows: Vec<(usize, usize)> = picks
        .iter()
        .flat_map(|&qbk| (qbk * BLK..((qbk + 1) * BLK).min(s)).map(|i| (0, i)))
        .collect();
    assert_exact_port(
        "multi-pass",
        &pick_rows(&got, &dm, &rows),
        &pick_rows(&want, &dm, &rows),
    );
    let x = Qkv {
        q: &q,
        qv: pv,
        k: &k,
        kv: pv,
        v: &v,
        vv: pv,
    };
    let exact = exact_attention(&x, &dm, scale, None, None, &rows);
    let cos = cosine(&pick_rows(&got, &dm, &rows), &exact);
    assert!(cos >= 0.995, "multi-pass top-25% cosine {cos}");
}
