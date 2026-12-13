//! Models declared as data: a stem, one repeated block and a head, each a list of macro ops
//! over named BF16 token tensors, bound to checkpoint keys by name. A graph is checked against
//! the checkpoint's metadata before any device memory is taken, its stem and head weights stay
//! on the device, and its blocks go through `BlockStreamer` like those of a hand-written engine.
//!
//! Tensors are `[batch, seq, width]`. `seq` is a symbol the caller binds at each run (`"1"` is
//! one row per batch item). A tensor may be a view of a row range of another, which is how a
//! sequence is assembled from parts without a copy.

use crate::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobBuilder,
    BlobSink, BlockStreamer, LinearEncoding, LinearScratch, LinearSpec, ResidentPtrs,
    SliceBlobWriter,
};
use anyhow::{anyhow, bail, Context as _, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_layernorm_adaln_bf16, dk_qk_rms_rope_split_half_bf16,
    dk_rms_modulate_bf16, dk_rms_norm_bf16, dk_rms_tanh_gated_residual_bf16,
    dk_rms_tanh_resid_rms_modulate_bf16, dk_silu_bf16, dk_swiglu_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_safetensors::SafetensorsFile;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Arc;

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorDecl {
    pub width: usize,
    pub seq: String,
    /// `"bf16"` (default) or `"f32"`. Only inputs may be `f32`.
    #[serde(default)]
    pub dtype: Option<String>,
    /// `false` for a table shared by every batch item, such as rotary tables.
    #[serde(default = "yes")]
    pub per_batch: bool,
    /// Makes this tensor rows `start .. start + seq` of `view_of`, `start` being the sum of
    /// the named sequence symbols.
    #[serde(default)]
    pub view_of: Option<String>,
    #[serde(default)]
    pub start: Vec<String>,
}

/// `width` columns of tensor `t` starting at column `col`; the width comes from the op.
#[derive(Debug, Clone, Deserialize)]
pub struct Cols {
    pub t: String,
    #[serde(default)]
    pub col: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MacroOp {
    /// `out = x @ W^T + b`. Several `weights` prefixes are sibling layers on the same input,
    /// packed as one layer whose output is their outputs side by side.
    Linear { x: String, out: String, weights: Vec<String> },
    RmsNorm { x: String, out: String, weight: String, eps: f32 },
    Silu { x: String, out: String },
    /// `out = silu(x[:, :F]) * x[:, F:]`.
    Swiglu { x: String, out: String },
    /// `out = rms_norm(x) * (1 + scale)`.
    RmsModulate { x: String, out: String, weight: String, scale: Cols, eps: f32 },
    /// `x += tanh(gate) * rms_norm(branch)`.
    RmsTanhGatedResidual { x: String, branch: String, weight: String, gate: Cols, eps: f32 },
    /// Per-head RMSNorm then split-half rotary embedding of the query and key columns, in place.
    QkRmsRopeSplitHalf {
        q: Cols,
        k: Cols,
        q_weight: String,
        k_weight: String,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        cos: String,
        sin: String,
        eps: f32,
    },
    Attention { q: Cols, k: Cols, v: Cols, out: String, heads: usize, kv_heads: usize, head_dim: usize },
    /// `out = layer_norm(x) * (1 + scale)`, the norm without learned weights.
    LayernormModulate { x: String, out: String, scale: Cols, eps: f32 },
    /// `dst += src`.
    Add { dst: String, src: String },
}

impl MacroOp {
    fn reads(&self, name: &str) -> bool {
        match self {
            MacroOp::Linear { x, .. } | MacroOp::RmsNorm { x, .. } | MacroOp::Silu { x, .. } | MacroOp::Swiglu { x, .. } => x == name,
            MacroOp::RmsModulate { x, scale, .. } | MacroOp::LayernormModulate { x, scale, .. } => x == name || scale.t == name,
            MacroOp::RmsTanhGatedResidual { x, branch, gate, .. } => x == name || branch == name || gate.t == name,
            MacroOp::QkRmsRopeSplitHalf { q, k, cos, sin, .. } => q.t == name || k.t == name || cos == name || sin == name,
            MacroOp::Attention { q, k, v, .. } => q.t == name || k.t == name || v.t == name,
            MacroOp::Add { dst, src } => dst == name || src == name,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            MacroOp::Linear { .. } => "linear",
            MacroOp::RmsNorm { .. } => "rms_norm",
            MacroOp::Silu { .. } => "silu",
            MacroOp::Swiglu { .. } => "swiglu",
            MacroOp::RmsModulate { .. } => "rms_modulate",
            MacroOp::RmsTanhGatedResidual { .. } => "rms_tanh_gated_residual",
            MacroOp::QkRmsRopeSplitHalf { .. } => "qk_rms_rope_split_half",
            MacroOp::Attention { .. } => "attention",
            MacroOp::LayernormModulate { .. } => "layernorm_modulate",
            MacroOp::Add { .. } => "add",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphDesc {
    pub tensors: BTreeMap<String, TensorDecl>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    #[serde(default)]
    pub stem: Vec<MacroOp>,
    /// Checkpoint keys in these ops carry `{i}` for the block index.
    pub block: Vec<MacroOp>,
    pub num_blocks: usize,
    #[serde(default)]
    pub head: Vec<MacroOp>,
    /// `true` multiplies FP8 weights at full activation precision, as PyTorch does; `false`
    /// follows the checkpoint, which on cards with FP8 matrix cores also rounds activations.
    #[serde(default)]
    pub full_precision_activations: bool,
    /// The shapes the caller expects to run. Their working memory is taken before the blocks
    /// are placed, so a model that does not fit streams blocks instead of failing its first run.
    #[serde(default)]
    pub reserve: Option<RunShape>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunShape {
    pub batch: usize,
    pub seqs: BTreeMap<String, usize>,
}

/// Why a graph was refused. `op_index` counts through stem, block and head in that order.
#[derive(Debug, Clone)]
pub struct BlockGraphValidationError {
    pub code: &'static str,
    pub op_index: Option<usize>,
    pub op_kind: Option<&'static str>,
    pub message: String,
}

impl std::fmt::Display for BlockGraphValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // One JSON object, so the FFI caller can raise a typed error from the message.
        let detail = serde_json::json!({
            "code": self.code,
            "op_index": self.op_index,
            "op_kind": self.op_kind,
            "message": self.message,
        });
        write!(f, "BlockGraphValidationError {detail}")
    }
}

impl std::error::Error for BlockGraphValidationError {}

type VResult<T> = std::result::Result<T, BlockGraphValidationError>;

struct Checker<'a> {
    desc: &'a GraphDesc,
    st: &'a SafetensorsFile,
    written: HashSet<String>,
    /// Stands in for `{i}` in checkpoint keys.
    block: usize,
    op_index: usize,
    op_kind: &'static str,
}

impl Checker<'_> {
    fn err<T>(&self, code: &'static str, message: String) -> VResult<T> {
        Err(BlockGraphValidationError {
            code,
            op_index: Some(self.op_index),
            op_kind: Some(self.op_kind),
            message,
        })
    }

    fn decl(&self, name: &str) -> VResult<&TensorDecl> {
        match self.desc.tensors.get(name) {
            Some(d) => Ok(d),
            None => self.err("UnknownTensor", format!("tensor '{name}' is not declared")),
        }
    }

    fn read(&self, name: &str) -> VResult<&TensorDecl> {
        let d = self.decl(name)?;
        let views: Vec<&String> = self
            .desc
            .tensors
            .iter()
            .filter(|(_, v)| v.view_of.as_deref() == Some(name))
            .map(|(n, _)| n)
            .collect();
        let via_views = !views.is_empty() && views.iter().all(|v| self.written.contains(*v));
        let via_base = d.view_of.as_ref().is_some_and(|b| self.written.contains(b));
        if !(self.written.contains(name) || via_views || via_base) {
            return self.err(
                "UninitializedTensor",
                format!("tensor '{name}' is read before an input or an earlier op wrote it"),
            );
        }
        Ok(d)
    }

    fn read_bf16(&self, name: &str) -> VResult<&TensorDecl> {
        let d = self.read(name)?;
        if d.dtype.as_deref().unwrap_or("bf16") != "bf16" || !d.per_batch {
            return self.err("DtypeMismatch", format!("tensor '{name}' must be a per-batch bf16 tensor"));
        }
        Ok(d)
    }

    fn write(&mut self, name: &str) -> VResult<TensorDecl> {
        let d = self.decl(name)?.clone();
        if d.dtype.as_deref().unwrap_or("bf16") != "bf16" || !d.per_batch {
            return self.err("DtypeMismatch", format!("tensor '{name}' is written but is not a per-batch bf16 tensor"));
        }
        self.written.insert(name.to_string());
        Ok(d)
    }

    fn same(&self, what: &str, a: (&str, usize), b: (&str, usize)) -> VResult<()> {
        if a.1 != b.1 {
            return self.err(
                "ShapeMismatch",
                format!("{what}: '{}' is {} and '{}' is {}", a.0, a.1, b.0, b.1),
            );
        }
        Ok(())
    }

    fn same_seq(&self, a: (&str, &TensorDecl), b: (&str, &TensorDecl)) -> VResult<()> {
        if a.1.seq != b.1.seq {
            return self.err(
                "ShapeMismatch",
                format!("'{}' has sequence '{}' and '{}' has '{}'", a.0, a.1.seq, b.0, b.1.seq),
            );
        }
        Ok(())
    }

    fn vec_key(&self, key: &str, len: usize) -> VResult<()> {
        let key = key.replace("{i}", &self.block.to_string());
        match self.st.meta(&key) {
            Ok(m) if m.shape.iter().product::<usize>() == len => Ok(()),
            Ok(m) => self.err("ShapeMismatch", format!("checkpoint tensor '{key}' has shape {:?}, expected {len} values", m.shape)),
            Err(_) => self.err("MissingWeightKey", format!("checkpoint has no tensor '{key}'")),
        }
    }

    /// Columns `c.col .. c.col + width` of a per-batch modulation tensor (`seq == "1"`).
    fn modulation(&self, c: &Cols, width: usize) -> VResult<()> {
        let d = self.read_bf16(&c.t)?;
        if d.seq != "1" {
            return self.err("ShapeMismatch", format!("'{}' modulates per batch item and must have sequence '1'", c.t));
        }
        if c.col + width > d.width {
            return self.err("ShapeMismatch", format!("columns {}..{} do not fit '{}' of width {}", c.col, c.col + width, c.t, d.width));
        }
        Ok(())
    }

    fn cols(&self, c: &Cols, width: usize) -> VResult<&TensorDecl> {
        let d = self.read_bf16(&c.t)?;
        if c.col + width > d.width {
            return self.err("ShapeMismatch", format!("columns {}..{} do not fit '{}' of width {}", c.col, c.col + width, c.t, d.width));
        }
        Ok(d)
    }

    fn op(&mut self, op: &MacroOp) -> VResult<()> {
        self.op_kind = op.kind();
        match op {
            MacroOp::Linear { x, out, weights } => {
                let xd = self.read_bf16(x)?.clone();
                let od = self.write(out)?;
                self.same_seq((x, &xd), (out, &od))?;
                if x == out {
                    return self.err("ShapeMismatch", format!("linear cannot write its own input '{x}'"));
                }
                let mut total = 0usize;
                for w in weights {
                    let w0 = w.replace("{i}", &self.block.to_string());
                    let Ok((n, k)) = self.st.linear_logical_shape(&w0) else {
                        return self.err("MissingWeightKey", format!("checkpoint has no linear layer '{w0}'"));
                    };
                    self.same("linear input width", (x, xd.width), (&w0, k))?;
                    total += n;
                }
                self.same("linear output width", (out, od.width), ("the weights", total))?;
            }
            MacroOp::RmsNorm { x, out, weight, .. } => {
                let xd = self.read_bf16(x)?.clone();
                let od = self.write(out)?;
                self.same_seq((x, &xd), (out, &od))?;
                self.same("width", (x, xd.width), (out, od.width))?;
                self.vec_key(weight, xd.width)?;
            }
            MacroOp::Silu { x, out } | MacroOp::Swiglu { x, out } => {
                let xd = self.read_bf16(x)?.clone();
                let od = self.write(out)?;
                self.same_seq((x, &xd), (out, &od))?;
                let want = if matches!(op, MacroOp::Swiglu { .. }) { 2 * od.width } else { od.width };
                self.same("width", (x, xd.width), (out, want))?;
            }
            MacroOp::RmsModulate { x, out, weight, scale, .. } => {
                let xd = self.read_bf16(x)?.clone();
                let od = self.write(out)?;
                self.same_seq((x, &xd), (out, &od))?;
                self.same("width", (x, xd.width), (out, od.width))?;
                self.vec_key(weight, xd.width)?;
                self.modulation(scale, xd.width)?;
            }
            MacroOp::RmsTanhGatedResidual { x, branch, weight, gate, .. } => {
                let xd = self.read_bf16(x)?.clone();
                let bd = self.read_bf16(branch)?.clone();
                self.same_seq((x, &xd), (branch, &bd))?;
                self.same("width", (x, xd.width), (branch, bd.width))?;
                self.vec_key(weight, xd.width)?;
                self.modulation(gate, xd.width)?;
                self.write(x)?;
            }
            MacroOp::QkRmsRopeSplitHalf { q, k, q_weight, k_weight, heads, kv_heads, head_dim, cos, sin, .. } => {
                let qd = self.cols(q, heads * head_dim)?.clone();
                let kd = self.cols(k, kv_heads * head_dim)?.clone();
                self.same_seq((&q.t, &qd), (&k.t, &kd))?;
                if *head_dim == 0 || head_dim % 2 != 0 || *head_dim > 256 {
                    return self.err("ShapeMismatch", format!("head_dim {head_dim} must be even and at most 256"));
                }
                self.vec_key(q_weight, *head_dim)?;
                self.vec_key(k_weight, *head_dim)?;
                for t in [cos, sin] {
                    let d = self.read(t)?;
                    if d.dtype.as_deref() != Some("f32") || d.per_batch {
                        return self.err("DtypeMismatch", format!("rotary table '{t}' must be an f32 tensor shared by the batch"));
                    }
                    self.same_seq((t, d), (&q.t, &qd))?;
                    self.same("rotary table width", (t, d.width), ("head_dim / 2", head_dim / 2))?;
                }
                self.write(&q.t)?;
                self.write(&k.t)?;
            }
            MacroOp::Attention { q, k, v, out, heads, kv_heads, head_dim } => {
                if *kv_heads == 0 || heads % kv_heads != 0 {
                    return self.err("ShapeMismatch", format!("{heads} query heads are not a multiple of {kv_heads} key heads"));
                }
                let qd = self.cols(q, heads * head_dim)?.clone();
                let kd = self.cols(k, kv_heads * head_dim)?.clone();
                let vd = self.cols(v, kv_heads * head_dim)?.clone();
                let od = self.write(out)?;
                self.same_seq((&q.t, &qd), (&k.t, &kd))?;
                self.same_seq((&q.t, &qd), (&v.t, &vd))?;
                self.same_seq((&q.t, &qd), (out, &od))?;
                self.same("attention output width", (out, od.width), ("heads * head_dim", heads * head_dim))?;
            }
            MacroOp::LayernormModulate { x, out, scale, .. } => {
                let xd = self.read_bf16(x)?.clone();
                let od = self.write(out)?;
                self.same_seq((x, &xd), (out, &od))?;
                self.same("width", (x, xd.width), (out, od.width))?;
                self.modulation(scale, xd.width)?;
            }
            MacroOp::Add { dst, src } => {
                let dd = self.read_bf16(dst)?.clone();
                let sd = self.read_bf16(src)?.clone();
                self.same_seq((dst, &dd), (src, &sd))?;
                self.same("width", (dst, dd.width), (src, sd.width))?;
                self.write(dst)?;
            }
        }
        self.op_index += 1;
        Ok(())
    }
}

/// Checks a graph against a checkpoint's metadata. Touches no device.
pub fn validate(desc: &GraphDesc, st: &SafetensorsFile) -> VResult<()> {
    let structural = |code, message| BlockGraphValidationError { code, op_index: None, op_kind: None, message };
    if desc.num_blocks == 0 || desc.block.is_empty() {
        return Err(structural("EmptyGraph", "a graph needs at least one block with one op".into()));
    }
    for (name, d) in &desc.tensors {
        if d.width == 0 {
            return Err(structural("ShapeMismatch", format!("tensor '{name}' has width 0")));
        }
        if let Some(base) = &d.view_of {
            match desc.tensors.get(base) {
                Some(b) if b.view_of.is_none() && b.width == d.width => {}
                Some(_) => return Err(structural("ShapeMismatch", format!("view '{name}' needs a base of the same width that is not itself a view"))),
                None => return Err(structural("UnknownTensor", format!("view '{name}' is of undeclared tensor '{base}'"))),
            }
        }
    }
    for name in desc.inputs.iter().chain(&desc.outputs) {
        if !desc.tensors.contains_key(name) {
            return Err(structural("UnknownTensor", format!("input or output '{name}' is not declared")));
        }
    }
    let mut c = Checker { desc, st, written: desc.inputs.iter().cloned().collect(), block: 0, op_index: 0, op_kind: "" };
    for op in &desc.stem {
        c.op(op)?;
    }
    // Every block is checked, so a checkpoint with fewer blocks than declared is refused here.
    for block in 0..desc.num_blocks {
        c.block = block;
        c.op_index = desc.stem.len();
        for op in &desc.block {
            c.op(op)?;
        }
    }
    c.block = 0;
    for op in &desc.head {
        c.op(op)?;
    }
    for out in &desc.outputs {
        c.op_kind = "output";
        c.read(out)?;
    }
    Ok(())
}

/// Parses a graph and checks it against the checkpoint at `ckpt_path`. Touches no device.
pub fn validate_json(graph_json: &str, ckpt_path: &str) -> Result<GraphDesc> {
    let desc: GraphDesc = serde_json::from_str(graph_json).map_err(|e| anyhow!("block graph JSON: {e}"))?;
    validate(&desc, &SafetensorsFile::open(ckpt_path)?)?;
    Ok(desc)
}

/// Where one op's weights sit in its packed blob.
#[derive(Debug, Clone)]
enum Packed {
    None,
    Linear(LinearSpec),
    Vecs([usize; 2]),
}

fn pack_vec(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = sink.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn pack_ops(st: &SafetensorsFile, ops: &[MacroOp], block: usize, full_precision: bool, sink: &mut impl BlobSink) -> Result<Vec<Packed>> {
    let key = |k: &String| k.replace("{i}", &block.to_string());
    // Pack small norm vectors together at the front of the block before any `Linear` matrix so
    // unannounced norm bytes share a single 2 MiB page when `WeightArena` streams by operation.
    let mut out: Vec<Packed> = (0..ops.len()).map(|_| Packed::None).collect();
    for (idx, op) in ops.iter().enumerate() {
        out[idx] = match op {
            MacroOp::RmsNorm { weight, .. }
            | MacroOp::RmsModulate { weight, .. }
            | MacroOp::RmsTanhGatedResidual { weight, .. } => Packed::Vecs([pack_vec(st, &key(weight), sink)?, 0]),
            MacroOp::QkRmsRopeSplitHalf { q_weight, k_weight, .. } => {
                Packed::Vecs([pack_vec(st, &key(q_weight), sink)?, pack_vec(st, &key(k_weight), sink)?])
            }
            _ => Packed::None,
        };
    }
    for (idx, op) in ops.iter().enumerate() {
        if let MacroOp::Linear { weights, .. } = op {
            let keys: Vec<String> = weights.iter().map(&key).collect();
            let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            let mut spec = if refs.len() == 1 {
                pack_linear(st, refs[0], DType::BF16, None, sink)?
            } else {
                pack_combined_linears(st, &refs, DType::BF16, sink)?
            };
            if let LinearEncoding::Fp8E4M3 { full_precision_mm, .. } = &mut spec.encoding {
                *full_precision_mm |= full_precision;
            }
            out[idx] = Packed::Linear(spec);
        }
    }
    Ok(out)
}

fn packed_bytes(st: &SafetensorsFile, ops: &[MacroOp], block: usize) -> Result<usize> {
    let key = |k: &String| k.replace("{i}", &block.to_string());
    let align = |v: usize| (v + 255) & !255;
    let mut bytes = 4096usize;
    for op in ops {
        match op {
            MacroOp::Linear { weights, .. } => {
                for w in weights {
                    bytes += estimate_packed_linear_bytes(st, &key(w), DType::BF16)?;
                }
            }
            MacroOp::RmsNorm { weight, .. }
            | MacroOp::RmsModulate { weight, .. }
            | MacroOp::RmsTanhGatedResidual { weight, .. } => bytes += align(st.bf16_byte_len(&key(weight))?),
            MacroOp::QkRmsRopeSplitHalf { q_weight, k_weight, .. } => {
                bytes += align(st.bf16_byte_len(&key(q_weight))?) + align(st.bf16_byte_len(&key(k_weight))?)
            }
            _ => {}
        }
    }
    Ok(((bytes + 4095) & !4095) + (1 << 20))
}

/// Outputs of `swiglu` ops whose only reader is the linear layer right after them. That layer
/// applies the activation while it reads its input, so these tensors are never materialized.
fn fused_swiglu_outputs(desc: &GraphDesc) -> HashSet<String> {
    let all = || desc.stem.iter().chain(&desc.block).chain(&desc.head);
    let mut fused = HashSet::new();
    for ops in [&desc.stem, &desc.block, &desc.head] {
        for pair in ops.windows(2) {
            if let (MacroOp::Swiglu { out, .. }, MacroOp::Linear { x, .. }) = (&pair[0], &pair[1]) {
                let is_view_or_base = desc.tensors[out].view_of.is_some()
                    || desc.tensors.values().any(|d| d.view_of.as_deref() == Some(out));
                if x == out
                    && all().filter(|o| o.reads(out)).count() == 1
                    && !desc.outputs.contains(out)
                    && !is_view_or_base
                {
                    fused.insert(out.clone());
                }
            }
        }
    }
    fused
}

/// Where each engine-owned tensor and the `exec_linear` scratch sit in the workspace.
struct Layout {
    offsets: HashMap<String, usize>,
    off_q: usize,
    off_scales: usize,
    off_i32: usize,
    off_act: usize,
    total: usize,
}

fn layout<'a>(
    desc: &GraphDesc,
    fused: &HashSet<String>,
    linears: impl Iterator<Item = (&'a MacroOp, &'a Packed)>,
    batch: usize,
    seq_len: &dyn Fn(&str) -> Result<usize>,
) -> Result<Layout> {
    let align = |v: usize| (v + 255) & !255;
    let mut offsets = HashMap::new();
    let mut bytes = 0usize;
    for (name, d) in &desc.tensors {
        let caller_owned = desc.inputs.contains(name) || desc.outputs.contains(name);
        if d.view_of.is_none() && !caller_owned && !fused.contains(name) {
            offsets.insert(name.clone(), bytes);
            bytes += align(batch * seq_len(&d.seq)? * d.width * 2);
        }
    }
    // Scratch by what each layer's execution path touches; see `exec_linear`.
    let (mut q, mut scales, mut i32s, mut act) = (0usize, 0usize, 48usize << 20, 0usize);
    for (op, packed) in linears {
        let (MacroOp::Linear { x, .. }, Packed::Linear(spec)) = (op, packed) else {
            continue;
        };
        let m = batch * seq_len(&desc.tensors[x].seq)?;
        let (k, n) = (spec.in_features, spec.out_features);
        match &spec.encoding {
            LinearEncoding::Dense { dtype: DType::BF16 | DType::F16, .. } => act = act.max(m * k * 2),
            LinearEncoding::Fp8E4M3 { svd: None, .. } => {
                // FP8 activations: the quantized input and its BF16 copy. Otherwise, and as the
                // fallback, weight tiles of 24 MiB are widened and multiplied one at a time.
                let tile_n = ((24usize << 20) / (k * 2)).max(64).min(n);
                q = q.max(m * k);
                scales = scales.max(m * 4);
                act = act.max(m * k * 2);
                i32s = i32s.max(align(tile_n * k * 2) + m * tile_n * 2);
            }
            _ => {
                q = q.max(m * k);
                scales = scales.max(m * (k / 16).max(4) * 4);
                i32s = i32s.max(m * n * 4);
                act = act.max(m * (3 * k + n) * 2);
            }
        }
    }
    let off_q = bytes;
    let off_scales = off_q + align(q + 4096);
    let off_i32 = off_scales + align(scales + 4096);
    let off_act = off_i32 + align(i32s);
    Ok(Layout { offsets, off_q, off_scales, off_i32, off_act, total: off_act + align(act + 4096) })
}

/// One tensor at one run: where it is and how its rows are laid out.
#[derive(Clone, Copy)]
struct Rt {
    ptr: *mut u8,
    width: usize,
    seq: usize,
    /// Bytes from one batch item to the next; 0 for a table shared by the batch.
    batch_stride: usize,
    /// Batch items follow each other without a gap, so one kernel call can cover them all.
    dense: bool,
}

impl Rt {
    unsafe fn at(&self, bi: usize, col: usize) -> *mut c_void {
        self.ptr.add(bi * self.batch_stride + col * 2) as *mut c_void
    }
}

struct Run<'a> {
    backend: &'a CudaBackend,
    tensors: &'a HashMap<String, Rt>,
    batch: usize,
    scratch: &'a LinearScratch,
    fused: &'a HashSet<String>,
}

impl Run<'_> {
    fn t(&self, name: &str) -> Rt {
        self.tensors[name]
    }

    /// Calls `f(first batch item, batch count)` once when every tensor is dense, else per item.
    fn spans(&self, tensors: &[Rt], mut f: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
        if tensors.iter().all(|t| t.dense) {
            f(0, self.batch)
        } else {
            (0..self.batch).try_for_each(|bi| f(bi, 1))
        }
    }

    unsafe fn exec(&self, ops: &[MacroOp], packed: &[Packed], w_base: *const c_void) -> Result<()> {
        let stream = self.backend.compute_stream();
        let w = |off: usize| (w_base as *const u8).add(off) as *const c_void;
        let mut i = 0;
        while i < ops.len() {
            match (&ops[i], &packed[i]) {
                (MacroOp::Linear { x, out, .. }, Packed::Linear(spec)) => {
                    let (xt, ot) = (self.t(x), self.t(out));
                    self.spans(&[xt, ot], |bi, nb| {
                        exec_linear(
                            self.backend, spec, w_base, xt.at(bi, 0), nb * xt.seq, DType::BF16, InputAct::None,
                            std::ptr::null(), 1e-6, EpilogueMode::None, std::ptr::null_mut(), std::ptr::null(),
                            std::ptr::null(), ot.at(bi, 0), self.scratch,
                        )
                    })?;
                }
                (MacroOp::RmsNorm { x, out, eps, .. }, Packed::Vecs(v)) => {
                    let (xt, ot) = (self.t(x), self.t(out));
                    self.spans(&[xt, ot], |bi, nb| {
                        dk_rms_norm_bf16(xt.at(bi, 0), w(v[0]), ot.at(bi, 0), (nb * xt.seq) as i64, xt.width as i64, *eps, 0, stream);
                        Ok(())
                    })?;
                }
                (MacroOp::Silu { x, out }, _) => {
                    let (xt, ot) = (self.t(x), self.t(out));
                    self.spans(&[xt, ot], |bi, nb| {
                        dk_silu_bf16(xt.at(bi, 0), ot.at(bi, 0), (nb * xt.seq * xt.width) as i64, stream);
                        Ok(())
                    })?;
                }
                (MacroOp::Swiglu { x, out }, _) => {
                    let xt = self.t(x);
                    if let (Some(MacroOp::Linear { x: lx, out: lout, .. }), Some(Packed::Linear(spec))) =
                        (ops.get(i + 1), packed.get(i + 1))
                    {
                        if lx == out && self.fused.contains(out) {
                            let lt = self.t(lout);
                            self.spans(&[xt, lt], |bi, nb| {
                                exec_linear(
                                    self.backend, spec, w_base, xt.at(bi, 0), nb * xt.seq, DType::BF16, InputAct::SwiGlu,
                                    std::ptr::null(), 1e-6, EpilogueMode::None, std::ptr::null_mut(), std::ptr::null(),
                                    std::ptr::null(), lt.at(bi, 0), self.scratch,
                                )
                            })?;
                            i += 2;
                            continue;
                        }
                    }
                    let ot = self.t(out);
                    self.spans(&[xt, ot], |bi, nb| {
                        dk_swiglu_bf16(xt.at(bi, 0), ot.at(bi, 0), (nb * xt.seq) as i64, ot.width as i64, stream);
                        Ok(())
                    })?;
                }
                (MacroOp::RmsModulate { x, out, scale, eps, .. }, Packed::Vecs(v)) => {
                    let (xt, ot, st) = (self.t(x), self.t(out), self.t(&scale.t));
                    self.spans(&[xt, ot], |bi, nb| {
                        dk_rms_modulate_bf16(
                            xt.at(bi, 0), w(v[0]), st.at(bi, scale.col), st.width as i64, ot.at(bi, 0),
                            nb as i32, xt.seq as i32, xt.width as i32, *eps, stream,
                        );
                        Ok(())
                    })?;
                }
                (MacroOp::RmsTanhGatedResidual { x, branch, gate, eps, .. }, Packed::Vecs(v)) => {
                    let (xt, bt, gt) = (self.t(x), self.t(branch), self.t(&gate.t));
                    // A modulated norm of the same tensor right after the residual shares its pass.
                    let fused = match (ops.get(i + 1), packed.get(i + 1)) {
                        (Some(MacroOp::RmsModulate { x: nx, out, scale, eps: neps, .. }), Some(Packed::Vecs(nv)))
                            if nx == x && neps == eps && self.t(out).seq == xt.seq =>
                        {
                            Some((self.t(out), self.t(&scale.t), scale.col, nv[0]))
                        }
                        _ => None,
                    };
                    if let Some((ot, st, scol, noff)) = fused {
                        self.spans(&[xt, bt, ot], |bi, nb| {
                            dk_rms_tanh_resid_rms_modulate_bf16(
                                xt.at(bi, 0), bt.at(bi, 0), w(v[0]), gt.at(bi, gate.col), gt.width as i64, w(noff),
                                st.at(bi, scol), st.width as i64, ot.at(bi, 0), nb as i32, xt.seq as i32,
                                xt.width as i32, *eps, stream,
                            );
                            Ok(())
                        })?;
                        i += 1;
                    } else {
                        self.spans(&[xt, bt], |bi, nb| {
                            dk_rms_tanh_gated_residual_bf16(
                                xt.at(bi, 0), bt.at(bi, 0), w(v[0]), gt.at(bi, gate.col), gt.width as i64,
                                nb as i32, xt.seq as i32, xt.width as i32, *eps, stream,
                            );
                            Ok(())
                        })?;
                    }
                }
                (MacroOp::QkRmsRopeSplitHalf { q, k, heads, kv_heads, head_dim, cos, sin, eps, .. }, Packed::Vecs(v)) => {
                    let (qt, kt) = (self.t(&q.t), self.t(&k.t));
                    for bi in 0..self.batch {
                        dk_qk_rms_rope_split_half_bf16(
                            qt.at(bi, q.col), qt.width as i64, kt.at(bi, k.col), kt.width as i64, w(v[0]), w(v[1]),
                            self.t(cos).ptr as *const f32, self.t(sin).ptr as *const f32, qt.seq as i64,
                            *heads as i32, *kv_heads as i32, *head_dim as i32, *head_dim as i32, *eps, 0, stream,
                        );
                    }
                }
                (MacroOp::Attention { q, k, v, out, heads, kv_heads, head_dim }, _) => {
                    let (qt, kt, vt, ot) = (self.t(&q.t), self.t(&k.t), self.t(&v.t), self.t(out));
                    self.spans(&[qt, kt, vt, ot], |bi, nb| {
                        flash_attn_bf16_checked(
                            qt.at(bi, q.col), qt.seq * qt.width, qt.width, kt.at(bi, k.col), kt.seq * kt.width, kt.width,
                            vt.at(bi, v.col), vt.seq * vt.width, vt.width, ot.at(bi, 0), nb, qt.seq, qt.seq,
                            *heads, *kv_heads, *head_dim, false, stream,
                        )
                    })?;
                }
                (MacroOp::LayernormModulate { x, out, scale, eps }, _) => {
                    let (xt, ot, st) = (self.t(x), self.t(out), self.t(&scale.t));
                    self.spans(&[xt, ot], |bi, nb| {
                        dk_layernorm_adaln_bf16(
                            xt.at(bi, 0), std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 0,
                            st.at(bi, scale.col), st.width as i64, 0, std::ptr::null(), std::ptr::null(), 1,
                            ot.at(bi, 0), nb as i32, xt.seq as i32, xt.width as i32, *eps, stream,
                        );
                        Ok(())
                    })?;
                }
                (MacroOp::Add { dst, src }, _) => {
                    let (dt, st) = (self.t(dst), self.t(src));
                    self.spans(&[dt, st], |bi, nb| {
                        dk_add_inplace_bf16(dt.at(bi, 0), st.at(bi, 0), (nb * dt.seq * dt.width) as i64, stream);
                        Ok(())
                    })?;
                }
                (op, _) => bail!("block graph op '{}' has no packed weights", op.kind()),
            }
            i += 1;
        }
        Ok(())
    }
}


pub struct BlockGraphEngine {
    backend: Arc<CudaBackend>,
    desc: GraphDesc,
    stem_head: BlockStreamer,
    stem_packed: Vec<Packed>,
    head_packed: Vec<Packed>,
    block_packed: Vec<Vec<Packed>>,
    streamer: BlockStreamer,
    fused: HashSet<String>,
    ws: ManagedWorkspace,
}

unsafe impl Send for BlockGraphEngine {}

impl BlockGraphEngine {
    /// Parses and validates `graph_json` against the checkpoint, then loads its weights.
    pub fn load(backend: &Arc<CudaBackend>, graph_json: &str, ckpt_path: &str) -> Result<Self> {
        let desc: GraphDesc = serde_json::from_str(graph_json).map_err(|e| anyhow!("block graph JSON: {e}"))?;
        let st = SafetensorsFile::open(ckpt_path)?;
        validate(&desc, &st)?;

        let full = desc.full_precision_activations;
        let stem_head_cap = packed_bytes(&st, &desc.stem, 0)? + packed_bytes(&st, &desc.head, 0)?;
        let (mut stem_head_specs, stem_head) = BlockStreamer::build_streaming_with_caps(
            backend,
            &[stem_head_cap],
            0,
            |_, writer: &mut SliceBlobWriter<'_>| {
                Ok((
                    pack_ops(&st, &desc.stem, 0, full, writer)?,
                    pack_ops(&st, &desc.head, 0, full, writer)?,
                ))
            },
            |_| {
                let mut b = BlobBuilder::with_capacity(stem_head_cap);
                let sp = (
                    pack_ops(&st, &desc.stem, 0, full, &mut b)?,
                    pack_ops(&st, &desc.head, 0, full, &mut b)?,
                );
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to load block graph stem and head weights")?;
        let (stem_packed, head_packed) = stem_head_specs.pop().unwrap();
        let _stem_held = stem_head
            .in_weight_arena()
            .then(|| stem_head.hold_resident())
            .transpose()?;

        let caps: Vec<usize> = (0..desc.num_blocks)
            .map(|i| packed_bytes(&st, &desc.block, i))
            .collect::<Result<_>>()?;
        let fused = fused_swiglu_outputs(&desc);
        let mut ws = ManagedWorkspace::new(backend);
        if let Some(shape) = &desc.reserve {
            // Every block has the layers of block 0, so its packing sizes the scratch.
            let probe = pack_ops(&st, &desc.block, 0, full, &mut BlobBuilder::with_capacity(caps[0]))?;
            let linears = desc
                .stem
                .iter()
                .zip(&stem_packed)
                .chain(desc.head.iter().zip(&head_packed))
                .chain(desc.block.iter().zip(&probe));
            let seq_len = |name: &str| -> Result<usize> {
                Ok(if name == "1" {
                    1
                } else {
                    *shape
                        .seqs
                        .get(name)
                        .ok_or_else(|| anyhow!("block graph reserve: sequence '{name}' is not given"))?
                })
            };
            ws.fit(layout(&desc, &fused, linears, shape.batch, &seq_len)?.total)?;
        }
        let (block_packed, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &caps,
            0,
            |bi, writer: &mut SliceBlobWriter<'_>| pack_ops(&st, &desc.block, bi, full, writer),
            |bi| {
                let mut b = BlobBuilder::with_capacity(caps[bi]);
                let packed = pack_ops(&st, &desc.block, bi, full, &mut b)?;
                Ok((packed, b.finish_vec()))
            },
        )?;
        ws.leave_idle();
        Ok(Self {
            backend: Arc::clone(backend),
            desc,
            stem_head,
            stem_packed,
            head_packed,
            block_packed,
            streamer,
            fused,
            ws,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.desc.num_blocks
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn park_to_pinned_host(&mut self) -> Result<()> {
        self.ws.release()?;
        self.stem_head.park_to_pinned_host()?;
        self.streamer.park_to_pinned_host()?;
        Ok(())
    }

    pub fn leave_idle(&mut self) {
        self.ws.leave_idle();
    }

    fn stem_head_weights(&self) -> Result<ResidentPtrs> {
        if self.stem_head.in_weight_arena() {
            self.stem_head.hold_resident()
        } else {
            self.stem_head
                .all_resident_ptrs()
                .context("the block graph stem and head weights are not on the device")
        }
    }

    /// Runs one forward pass. `seqs` binds every sequence symbol the graph uses; `io` gives a
    /// device pointer for every input and output, each `[batch, seq, width]` contiguous.
    ///
    /// # Safety
    /// Every pointer must be valid device memory of its tensor's declared size.
    pub unsafe fn run(&mut self, batch: usize, seqs: &[(&str, usize)], io: &[(&str, *mut c_void)]) -> Result<()> {
        let seq_len = |name: &str| -> Result<usize> {
            if name == "1" {
                return Ok(1);
            }
            seqs.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, len)| *len)
                .ok_or_else(|| anyhow!("block graph run: sequence '{name}' is not bound"))
        };
        let lay = {
            let block_linears = self.block_packed.iter().flat_map(|p| self.desc.block.iter().zip(p));
            let linears = self.desc.stem.iter().zip(&self.stem_packed).chain(self.desc.head.iter().zip(&self.head_packed)).chain(block_linears);
            layout(&self.desc, &self.fused, linears, batch, &seq_len)?
        };
        self.ws.fit(lay.total)?;
        let stem_head_held = self.stem_head_weights()?;
        let stem_head_ptr = stem_head_held[0];
        let base = self.ws.as_ptr() as *mut u8;
        let scratch = LinearScratch {
            q_act_i8: base.add(lay.off_q) as *mut i8,
            row_scales: base.add(lay.off_scales) as *mut f32,
            c_i32: base.add(lay.off_i32) as *mut i32,
            act_buf: base.add(lay.off_act) as *mut c_void,
        };

        let mut tensors: HashMap<String, Rt> = HashMap::new();
        for (name, d) in &self.desc.tensors {
            let Some(_) = d.view_of else {
                let ptr = match io.iter().find(|(n, _)| n == name) {
                    Some((_, p)) if !p.is_null() => *p as *mut u8,
                    Some(_) => bail!("block graph run: null pointer for '{name}'"),
                    None if self.fused.contains(name) => continue,
                    None => base.add(lay.offsets[name]),
                };
                let seq = seq_len(&d.seq)?;
                let batch_stride = if d.per_batch { seq * d.width * 2 } else { 0 };
                tensors.insert(name.clone(), Rt { ptr, width: d.width, seq, batch_stride, dense: true });
                continue;
            };
        }
        for name in self.desc.inputs.iter().chain(&self.desc.outputs) {
            if !io.iter().any(|(n, _)| n == name) {
                bail!("block graph run: no pointer given for '{name}'");
            }
        }
        for (name, d) in &self.desc.tensors {
            if let Some(base_name) = &d.view_of {
                let b = tensors[base_name];
                let mut start = 0usize;
                for s in &d.start {
                    start += seq_len(s)?;
                }
                let seq = seq_len(&d.seq)?;
                if start + seq > b.seq {
                    bail!("block graph run: view '{name}' covers rows {start}..{} of '{base_name}', which has {}", start + seq, b.seq);
                }
                tensors.insert(
                    name.clone(),
                    Rt {
                        ptr: b.ptr.add(start * b.width * 2),
                        width: b.width,
                        seq,
                        batch_stride: b.batch_stride,
                        dense: batch == 1 || seq == b.seq,
                    },
                );
            }
        }

        let res = (|| -> Result<()> {
            let run = Run { backend: &self.backend, tensors: &tensors, batch, scratch: &scratch, fused: &self.fused };
            run.exec(&self.desc.stem, &self.stem_packed, stem_head_ptr)?;
            let (block_ops, block_packed, fused) = (&self.desc.block, &self.block_packed, &self.fused);
            self.streamer.run_all(None, |bi, w_ptr, be| {
                let run = Run { backend: be, tensors: &tensors, batch, scratch: &scratch, fused };
                run.exec(block_ops, &block_packed[bi], w_ptr)
            })?;
            run.exec(&self.desc.head, &self.head_packed, stem_head_ptr)
        })();
        self.ws.leave_idle();
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(block: &str, tensors: &str) -> GraphDesc {
        serde_json::from_str(&format!(
            r#"{{"tensors": {{"x": {{"width": 8, "seq": "S"}}, "y": {{"width": 4, "seq": "S"}}{tensors}}},
                "inputs": ["x"], "outputs": ["y"], "num_blocks": 2, "block": [{block}]}}"#
        ))
        .unwrap()
    }

    /// A graph is refused, with the failing op named, when a tensor is read before anything
    /// wrote it, a width disagrees with the checkpoint, or a checkpoint key is absent; a graph
    /// that fits is accepted. No device is involved.
    #[test]
    fn validation_names_the_op_and_the_reason() {
        let path = std::env::temp_dir().join(format!("dk_block_graph_validate_{}.safetensors", std::process::id()));
        let zeros = [0.0f32; 64];
        dinkster_safetensors::write_f32_safetensors(
            &path,
            &[
                ("blocks.0.proj.weight", &[4, 8], &zeros[..32]),
                ("blocks.1.proj.weight", &[4, 8], &zeros[..32]),
                ("blocks.0.norm.weight", &[8], &zeros[..8]),
            ],
        )
        .unwrap();
        let st = SafetensorsFile::open(&path).unwrap();
        let linear = r#"{"op": "linear", "x": "x", "out": "y", "weights": ["blocks.{i}.proj"]}"#;
        assert!(validate(&graph(linear, ""), &st).is_ok());

        let refused = |block: &str, tensors: &str| validate(&graph(block, tensors), &st).unwrap_err();
        let e = refused(
            &format!(r#"{{"op": "silu", "x": "t", "out": "t2"}}, {linear}"#),
            r#", "t": {"width": 8, "seq": "S"}, "t2": {"width": 8, "seq": "S"}"#,
        );
        assert_eq!((e.code, e.op_index, e.op_kind), ("UninitializedTensor", Some(0), Some("silu")));
        let e = refused(
            &format!(r#"{linear}, {{"op": "linear", "x": "y", "out": "z", "weights": ["blocks.{{i}}.proj"]}}"#),
            r#", "z": {"width": 4, "seq": "S"}"#,
        );
        assert_eq!((e.code, e.op_index), ("ShapeMismatch", Some(1)));
        let e = refused(r#"{"op": "linear", "x": "x", "out": "y", "weights": ["blocks.{i}.missing"]}"#, "");
        assert_eq!((e.code, e.op_index), ("MissingWeightKey", Some(0)));
        // The second block's norm weight is absent from the checkpoint.
        let e = refused(
            &format!(r#"{{"op": "rms_norm", "x": "x", "out": "t", "weight": "blocks.{{i}}.norm.weight", "eps": 1e-5}}, {linear}"#),
            r#", "t": {"width": 8, "seq": "S"}"#,
        );
        assert_eq!((e.code, e.op_index, e.message.contains("blocks.1.norm.weight")), ("MissingWeightKey", Some(0), true));
        let e = refused(&format!(r#"{{"op": "swiglu", "x": "x", "out": "t"}}, {linear}"#), r#", "t": {"width": 8, "seq": "S"}"#);
        assert_eq!((e.code, e.op_kind), ("ShapeMismatch", Some("swiglu")));
        drop(st);
        let _ = std::fs::remove_file(&path);
    }
}
