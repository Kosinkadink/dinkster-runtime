//! Vision tower of Qwen3-VL: a ViT with 2D rotary positions, a patch merger, and the
//! DeepStack mergers whose outputs the language model adds after its first layers.
//!
//! The weights are blocks of a `BlockStreamer`, so they sit in the weight arena and are
//! paged like any model's: block 0 is the patch embedding, blocks `1..=depth` are the
//! transformer blocks (a block followed by a DeepStack merger carries it), and the last
//! block is the patch merger. Activations are in a `ManagedWorkspace`.

use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_cast_bf16_to_f32, dk_cast_f32_to_bf16, dk_gelu_exact_bf16,
    dk_layer_norm_bf16, dk_qk_rms_rope_split_half_bf16, flash_attn_bf16_checked, EpilogueMode,
    InputAct,
};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_linear, BlobBuilder, BlobSink, BlockStreamer,
    LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const LAYER_NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 10000.0;
const NUM_HEADS: usize = 16;
const PATCH_SIZE: usize = 16;
const TEMPORAL_PATCH_SIZE: usize = 2;
const MERGE_SIZE: usize = 2;
const MERGE_UNIT: usize = MERGE_SIZE * MERGE_SIZE;

/// Shape of a Qwen3-VL vision tower, read from its checkpoint.
#[derive(Debug, Clone)]
pub struct Qwen3VlVisionArch {
    pub key_prefix: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub depth: usize,
    /// Width of the language model, which the mergers project to.
    pub out_hidden_size: usize,
    /// Side of the square grid of learned position embeddings.
    pub pos_grid_side: usize,
    /// Blocks whose output a DeepStack merger reads, in order.
    pub deepstack_blocks: Vec<usize>,
}

impl Qwen3VlVisionArch {
    /// `None` when the checkpoint has no vision tower.
    pub fn detect(st: &SafetensorsFile) -> Result<Option<Self>> {
        let Some(key_prefix) = ["visual.", "model.visual."]
            .into_iter()
            .find(|p| st.contains(&format!("{p}pos_embed.weight")))
        else {
            return Ok(None);
        };
        let pos = st.meta(&format!("{key_prefix}pos_embed.weight"))?;
        let hidden_size = pos.shape[1];
        let pos_grid_side = (pos.shape[0] as f64).sqrt().round() as usize;
        ensure!(
            pos_grid_side * pos_grid_side == pos.shape[0],
            "vision position embeddings are not a square grid"
        );
        let mut depth = 0;
        while st.contains(&format!("{key_prefix}blocks.{depth}.attn.qkv.weight")) {
            depth += 1;
        }
        ensure!(depth > 0, "vision tower has no blocks");
        let intermediate_size = st
            .meta(&format!("{key_prefix}blocks.0.mlp.linear_fc1.weight"))?
            .shape[0];
        let out_hidden_size = st
            .meta(&format!("{key_prefix}merger.linear_fc2.weight"))?
            .shape[0];
        let mut mergers = 0;
        while st.contains(&format!(
            "{key_prefix}deepstack_merger_list.{mergers}.linear_fc1.weight"
        )) {
            mergers += 1;
        }
        // The blocks read are fixed per model size and not stored in the checkpoint.
        let deepstack_blocks = match (depth, mergers) {
            (_, 0) => Vec::new(),
            (27, 3) => vec![8, 16, 24],
            (24, 3) => vec![5, 11, 17],
            _ => bail!(
                "no known DeepStack layout for a vision tower of {depth} blocks and {mergers} mergers"
            ),
        };
        Ok(Some(Self {
            key_prefix: key_prefix.to_string(),
            hidden_size,
            intermediate_size,
            depth,
            out_hidden_size,
            pos_grid_side,
            deepstack_blocks,
        }))
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / NUM_HEADS
    }

    fn patch_values(&self) -> usize {
        3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
    }

    fn merge_dim(&self) -> usize {
        self.hidden_size * MERGE_UNIT
    }
}

struct MergerSpec {
    norm_w: usize,
    norm_b: usize,
    fc1: LinearSpec,
    fc2: LinearSpec,
}

struct VitBlockSpec {
    norm1_w: usize,
    norm1_b: usize,
    norm2_w: usize,
    norm2_b: usize,
    qkv: LinearSpec,
    proj: LinearSpec,
    fc1: LinearSpec,
    fc2: LinearSpec,
    deepstack: Option<MergerSpec>,
}

enum VisionBlockSpec {
    PatchEmbed(LinearSpec),
    Vit(Box<VitBlockSpec>),
    Merger(MergerSpec),
}

fn pack_merger(st: &SafetensorsFile, pfx: &str, b: &mut impl BlobSink) -> Result<MergerSpec> {
    Ok(MergerSpec {
        norm_w: b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm.weight"))?),
        norm_b: b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm.bias"))?),
        fc1: pack_linear(st, &format!("{pfx}.linear_fc1"), DType::BF16, None, b)?,
        fc2: pack_linear(st, &format!("{pfx}.linear_fc2"), DType::BF16, None, b)?,
    })
}

fn merger_bytes(st: &SafetensorsFile, pfx: &str) -> Result<usize> {
    Ok(
        estimate_packed_linear_bytes(st, &format!("{pfx}.linear_fc1"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.linear_fc2"), DType::BF16)?
            + (1 << 20),
    )
}

fn deepstack_slot(arch: &Qwen3VlVisionArch, vit_block: usize) -> Option<usize> {
    arch.deepstack_blocks.iter().position(|&b| b == vit_block)
}

fn pack_vision_block(
    st: &SafetensorsFile,
    arch: &Qwen3VlVisionArch,
    i: usize,
    b: &mut impl BlobSink,
) -> Result<VisionBlockSpec> {
    let p = &arch.key_prefix;
    if i == 0 {
        // The patch embedding is a convolution whose kernel is its stride: a linear layer
        // over the flattened patch.
        let spec = pack_linear(st, &format!("{p}patch_embed.proj"), DType::BF16, None, b)?;
        ensure!(
            spec.in_features == arch.patch_values() && spec.out_features == arch.hidden_size,
            "vision patch embedding has an unexpected shape"
        );
        return Ok(VisionBlockSpec::PatchEmbed(spec));
    }
    if i == arch.depth + 1 {
        return Ok(VisionBlockSpec::Merger(pack_merger(
            st,
            &format!("{p}merger"),
            b,
        )?));
    }
    let l = i - 1;
    let pfx = format!("{p}blocks.{l}");
    let norm1_w = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
    let norm1_b = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.bias"))?);
    let norm2_w = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
    let norm2_b = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.bias"))?);
    let qkv = pack_linear(st, &format!("{pfx}.attn.qkv"), DType::BF16, None, b)?;
    let proj = pack_linear(st, &format!("{pfx}.attn.proj"), DType::BF16, None, b)?;
    let fc1 = pack_linear(st, &format!("{pfx}.mlp.linear_fc1"), DType::BF16, None, b)?;
    let fc2 = pack_linear(st, &format!("{pfx}.mlp.linear_fc2"), DType::BF16, None, b)?;
    let deepstack = match deepstack_slot(arch, l) {
        Some(slot) => Some(pack_merger(
            st,
            &format!("{p}deepstack_merger_list.{slot}"),
            b,
        )?),
        None => None,
    };
    Ok(VisionBlockSpec::Vit(Box::new(VitBlockSpec {
        norm1_w,
        norm1_b,
        norm2_w,
        norm2_b,
        qkv,
        proj,
        fc1,
        fc2,
        deepstack,
    })))
}

fn vision_block_caps(st: &SafetensorsFile, arch: &Qwen3VlVisionArch) -> Result<Vec<usize>> {
    let p = &arch.key_prefix;
    let lin = |name: &str| estimate_packed_linear_bytes(st, name, DType::BF16);
    let mut caps = Vec::with_capacity(arch.depth + 2);
    caps.push(lin(&format!("{p}patch_embed.proj"))? + (1 << 20));
    for l in 0..arch.depth {
        let pfx = format!("{p}blocks.{l}");
        let mut bytes = lin(&format!("{pfx}.attn.qkv"))?
            + lin(&format!("{pfx}.attn.proj"))?
            + lin(&format!("{pfx}.mlp.linear_fc1"))?
            + lin(&format!("{pfx}.mlp.linear_fc2"))?
            + (1 << 20);
        if let Some(slot) = deepstack_slot(arch, l) {
            bytes += merger_bytes(st, &format!("{p}deepstack_merger_list.{slot}"))?;
        }
        caps.push(bytes);
    }
    caps.push(merger_bytes(st, &format!("{p}merger"))?);
    Ok(caps)
}

/// What the vision tower returns for one image or frame pair of `grid_h` by `grid_w`
/// patches: one row of the language model's width per `MERGE_SIZE` by `MERGE_SIZE` patches.
#[derive(Debug, Clone)]
pub struct VisionTowerOutput {
    pub tokens: usize,
    pub width: usize,
    /// `[tokens, width]`, the embeddings that stand in the prompt.
    pub merged: Vec<f32>,
    /// One `[tokens, width]` per DeepStack merger, in the order the language model adds them.
    pub deepstack: Vec<Vec<f32>>,
}

/// The Qwen3-VL vision tower with its weights in the weight arena.
pub struct Qwen3VlVisionTower {
    backend: Arc<CudaBackend>,
    arch: Qwen3VlVisionArch,
    /// The learned position embeddings, `[pos_grid_side^2, hidden_size]`. They are
    /// interpolated on the host for each grid, so they hold no device memory.
    pos_embed: Vec<f32>,
    specs: Vec<VisionBlockSpec>,
    streamer: BlockStreamer,
    ws: ManagedWorkspace,
    parked: bool,
}

impl Qwen3VlVisionTower {
    /// `None` when the checkpoint has no vision tower.
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Option<Self>> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        let Some(arch) = Qwen3VlVisionArch::detect(&st)? else {
            return Ok(None);
        };
        let pos_embed = st.read_f32_vec(&format!("{}pos_embed.weight", arch.key_prefix))?;
        let caps = vision_block_caps(&st, &arch)?;
        let (specs, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &caps,
            0,
            |i, sw| pack_vision_block(&st, &arch, i, sw),
            |i| {
                let mut b = BlobBuilder::with_capacity(caps[i]);
                let sp = pack_vision_block(&st, &arch, i, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to load the Qwen3-VL vision tower")?;
        Ok(Some(Self {
            backend: Arc::clone(backend),
            arch,
            pos_embed,
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
            parked: false,
        }))
    }

    pub fn arch(&self) -> &Qwen3VlVisionArch {
        &self.arch
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    /// Bilinear interpolation of the learned position grid to `grid_h` by `grid_w`, in the
    /// order of the patches: `MERGE_SIZE` by `MERGE_SIZE` groups, row-major within a group.
    fn position_embeddings(&self, grid_h: usize, grid_w: usize) -> Vec<f32> {
        let side = self.arch.pos_grid_side;
        let d = self.arch.hidden_size;
        // `torch.linspace(0, side - 1, n)` in f32, as the reference computes it.
        let line = |n: usize| -> Vec<(usize, usize, f32)> {
            (0..n)
                .map(|i| {
                    let v = if n == 1 {
                        0.0f32
                    } else {
                        let step = (side - 1) as f32 / (n - 1) as f32;
                        // linspace fills the second half from the end, which keeps the
                        // last point exact.
                        if i < n / 2 {
                            i as f32 * step
                        } else {
                            (side - 1) as f32 - (n - 1 - i) as f32 * step
                        }
                    };
                    let lo = v as usize;
                    let hi = (lo + 1).min(side - 1);
                    (lo, hi, v - lo as f32)
                })
                .collect()
        };
        let rows = line(grid_h);
        let cols = line(grid_w);
        let mut out = vec![0.0f32; grid_h * grid_w * d];
        let mut at = 0usize;
        for br in 0..grid_h / MERGE_SIZE {
            for bc in 0..grid_w / MERGE_SIZE {
                for ir in 0..MERGE_SIZE {
                    for ic in 0..MERGE_SIZE {
                        let (r0, r1, dh) = rows[br * MERGE_SIZE + ir];
                        let (c0, c1, dw) = cols[bc * MERGE_SIZE + ic];
                        let corners = [
                            (r0 * side + c0, (1.0 - dh) * (1.0 - dw)),
                            (r0 * side + c1, (1.0 - dh) * dw),
                            (r1 * side + c0, dh * (1.0 - dw)),
                            (r1 * side + c1, dh * dw),
                        ];
                        let dst = &mut out[at * d..(at + 1) * d];
                        for (idx, w) in corners {
                            let src = &self.pos_embed[idx * d..(idx + 1) * d];
                            for (o, s) in dst.iter_mut().zip(src) {
                                *o += s * w;
                            }
                        }
                        at += 1;
                    }
                }
            }
        }
        out
    }

    /// Rotary tables `[patches, head_dim / 2]`: the first half of a row turns by the
    /// patch's row, the second half by its column.
    fn rotary_tables(&self, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
        let pairs = self.arch.head_dim() / 2;
        let per_axis = pairs / 2;
        let rot_dim = self.arch.head_dim() / 2;
        let inv_freq: Vec<f32> = (0..per_axis)
            .map(|p| (1.0f64 / ROPE_THETA.powf((2 * p) as f64 / rot_dim as f64)) as f32)
            .collect();
        let n = grid_h * grid_w;
        let mut cos = vec![0.0f32; n * pairs];
        let mut sin = vec![0.0f32; n * pairs];
        let mut at = 0usize;
        for br in 0..grid_h / MERGE_SIZE {
            for bc in 0..grid_w / MERGE_SIZE {
                for ir in 0..MERGE_SIZE {
                    for ic in 0..MERGE_SIZE {
                        let row = (br * MERGE_SIZE + ir) as f32;
                        let col = (bc * MERGE_SIZE + ic) as f32;
                        for p in 0..per_axis {
                            let a = row * inv_freq[p];
                            cos[at * pairs + p] = a.cos();
                            sin[at * pairs + p] = a.sin();
                            let a = col * inv_freq[p];
                            cos[at * pairs + per_axis + p] = a.cos();
                            sin[at * pairs + per_axis + p] = a.sin();
                        }
                        at += 1;
                    }
                }
            }
        }
        (cos, sin)
    }

    /// Runs the tower over one image or frame pair. `patches` is `[grid_h * grid_w,
    /// 3 * 2 * 16 * 16]`, normalized, in the processor's order: `MERGE_SIZE` by
    /// `MERGE_SIZE` groups of patches, each patch channel, frame, row, column.
    pub fn encode(
        &mut self,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<VisionTowerOutput> {
        ensure!(
            grid_h > 0 && grid_w > 0 && grid_h % MERGE_SIZE == 0 && grid_w % MERGE_SIZE == 0,
            "a vision grid of {grid_h} by {grid_w} patches is not a multiple of {MERGE_SIZE}"
        );
        let n = grid_h * grid_w;
        let pv = self.arch.patch_values();
        ensure!(
            patches.len() == n * pv,
            "{} patch values given for a grid of {grid_h} by {grid_w}, which needs {}",
            patches.len(),
            n * pv
        );
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let d = self.arch.hidden_size;
        let mid = self.arch.intermediate_size;
        let md = self.arch.merge_dim();
        let out_d = self.arch.out_hidden_size;
        let tokens = n / MERGE_UNIT;
        let slots = self.arch.deepstack_blocks.len();
        let pairs = self.arch.head_dim() / 2;
        let max_k = pv.max(mid).max(md);
        let max_n = (3 * d).max(mid).max(md).max(out_d);

        let align = |x: usize| (x + 255) & !255;
        let off_x = 0usize;
        let off_norm = align(off_x + n * d * 2);
        let off_qkv = align(off_norm + n * d * 2);
        let off_attn = align(off_qkv + n * 3 * d * 2);
        let off_mid = align(off_attn + n * d * 2);
        let off_cos = align(off_mid + n * mid * 2);
        let off_sin = align(off_cos + n * pairs * 4);
        // Patches as given, then as 16-bit; the position embeddings share the area after
        // the patch embedding has read it.
        let off_in_f32 = align(off_sin + n * pairs * 4);
        let off_in = align(off_in_f32 + n * pv.max(d) * 4);
        let off_m1 = align(off_in + n * pv.max(d) * 2);
        let off_m2 = align(off_m1 + tokens * md * 2);
        let off_mout = align(off_m2 + tokens * md * 2);
        let off_out_f32 = align(off_mout + tokens * out_d * 2);
        let off_qi8 = align(off_out_f32 + (slots + 1) * tokens * out_d * 4);
        let off_row_sc = align(off_qi8 + n * max_k + 4096);
        let off_ci32 = align(off_row_sc + n * 4 + 4096);
        let off_act = align(off_ci32 + n * max_n * 4);
        let total = align(off_act + n * (3 * max_k + max_n) * 2);

        self.ws.fit(total)?;
        let ws = &self.ws;
        let stream = self.backend.compute_stream();
        ws.upload_slice(off_in_f32, patches, stream)?;
        unsafe {
            dk_cast_f32_to_bf16(
                ws.ptr_offset(off_in_f32) as *const f32,
                ws.ptr_offset(off_in),
                (n * pv) as i64,
                stream,
            );
        }
        let (cos, sin) = self.rotary_tables(grid_h, grid_w);
        ws.upload_slice(off_cos, &cos, stream)?;
        ws.upload_slice(off_sin, &sin, stream)?;
        let pos = self.position_embeddings(grid_h, grid_w);

        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(off_row_sc) as *mut f32,
            c_i32: ws.ptr_offset(off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };
        let specs = &self.specs;
        let arch = &self.arch;
        let head_dim = arch.head_dim();
        let null = std::ptr::null::<c_void>();

        // `fc2(gelu(fc1(norm(x))))` of a merger over `[tokens, merge_dim]` rows at `src`,
        // written as f32 to output slot `slot`. `norm_dim` is the width the norm runs over:
        // the patch width before merging for the main merger, the merged width for DeepStack.
        let run_merger = |be: &CudaBackend,
                          m: &MergerSpec,
                          blob: *const c_void,
                          norm_dim: usize,
                          slot: usize|
         -> Result<()> {
            unsafe {
                let s = be.compute_stream();
                let base = blob as *const u8;
                dk_layer_norm_bf16(
                    ws.ptr_offset(off_x),
                    base.add(m.norm_w) as *const c_void,
                    base.add(m.norm_b) as *const c_void,
                    ws.ptr_offset(off_m1),
                    (tokens * md / norm_dim) as i64,
                    norm_dim as i64,
                    LAYER_NORM_EPS,
                    s,
                );
                exec_linear(
                    be,
                    &m.fc1,
                    blob,
                    ws.ptr_offset(off_m1),
                    tokens,
                    DType::BF16,
                    InputAct::None,
                    null,
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_m2),
                    &scratch,
                )?;
                dk_gelu_exact_bf16(
                    ws.ptr_offset(off_m2),
                    ws.ptr_offset(off_m2),
                    (tokens * md) as i64,
                    s,
                );
                exec_linear(
                    be,
                    &m.fc2,
                    blob,
                    ws.ptr_offset(off_m2),
                    tokens,
                    DType::BF16,
                    InputAct::None,
                    null,
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_mout),
                    &scratch,
                )?;
                dk_cast_bf16_to_f32(
                    ws.ptr_offset(off_mout),
                    ws.ptr_offset(off_out_f32 + slot * tokens * out_d * 4) as *mut f32,
                    (tokens * out_d) as i64,
                    s,
                );
            }
            Ok(())
        };

        self.streamer.run_all(None, |i, blob, be| unsafe {
            let s = be.compute_stream();
            let base = blob as *const u8;
            let x = ws.ptr_offset(off_x);
            match &specs[i] {
                VisionBlockSpec::PatchEmbed(embed) => {
                    exec_linear(
                        be,
                        embed,
                        blob,
                        ws.ptr_offset(off_in),
                        n,
                        DType::BF16,
                        InputAct::None,
                        null,
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        x,
                        &scratch,
                    )?;
                    ws.upload_slice(off_in_f32, &pos, s)?;
                    dk_cast_f32_to_bf16(
                        ws.ptr_offset(off_in_f32) as *const f32,
                        ws.ptr_offset(off_in),
                        (n * d) as i64,
                        s,
                    );
                    dk_add_inplace_bf16(x, ws.ptr_offset(off_in), (n * d) as i64, s);
                }
                VisionBlockSpec::Vit(sp) => {
                    let normed = ws.ptr_offset(off_norm);
                    let qkv = ws.ptr_offset(off_qkv);
                    dk_layer_norm_bf16(
                        x,
                        base.add(sp.norm1_w) as *const c_void,
                        base.add(sp.norm1_b) as *const c_void,
                        normed,
                        n as i64,
                        d as i64,
                        LAYER_NORM_EPS,
                        s,
                    );
                    exec_linear(
                        be,
                        &sp.qkv,
                        blob,
                        normed,
                        n,
                        DType::BF16,
                        InputAct::None,
                        null,
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv,
                        &scratch,
                    )?;
                    let q = qkv;
                    let k = (qkv as *mut u8).add(d * 2) as *mut c_void;
                    let v = (qkv as *const u8).add(2 * d * 2) as *const c_void;
                    dk_qk_rms_rope_split_half_bf16(
                        q,
                        (3 * d) as i64,
                        k,
                        (3 * d) as i64,
                        null,
                        null,
                        ws.ptr_offset(off_cos) as *const f32,
                        ws.ptr_offset(off_sin) as *const f32,
                        n as i64,
                        NUM_HEADS as i32,
                        NUM_HEADS as i32,
                        head_dim as i32,
                        head_dim as i32,
                        // No weights and no epsilon: the queries and keys are turned, not
                        // normalized.
                        0.0,
                        0,
                        s,
                    );
                    flash_attn_bf16_checked(
                        q,
                        n * 3 * d,
                        3 * d,
                        k,
                        n * 3 * d,
                        3 * d,
                        v,
                        n * 3 * d,
                        3 * d,
                        ws.ptr_offset(off_attn),
                        1,
                        n,
                        n,
                        NUM_HEADS,
                        NUM_HEADS,
                        head_dim,
                        false,
                        s,
                    )?;
                    exec_linear(
                        be,
                        &sp.proj,
                        blob,
                        ws.ptr_offset(off_attn),
                        n,
                        DType::BF16,
                        InputAct::None,
                        null,
                        0.0,
                        EpilogueMode::AddResidual,
                        x,
                        std::ptr::null(),
                        std::ptr::null(),
                        x,
                        &scratch,
                    )?;
                    dk_layer_norm_bf16(
                        x,
                        base.add(sp.norm2_w) as *const c_void,
                        base.add(sp.norm2_b) as *const c_void,
                        normed,
                        n as i64,
                        d as i64,
                        LAYER_NORM_EPS,
                        s,
                    );
                    exec_linear(
                        be,
                        &sp.fc1,
                        blob,
                        normed,
                        n,
                        DType::BF16,
                        InputAct::None,
                        null,
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_mid),
                        &scratch,
                    )?;
                    exec_linear(
                        be,
                        &sp.fc2,
                        blob,
                        ws.ptr_offset(off_mid),
                        n,
                        DType::BF16,
                        InputAct::GeluTanh,
                        null,
                        0.0,
                        EpilogueMode::AddResidual,
                        x,
                        std::ptr::null(),
                        std::ptr::null(),
                        x,
                        &scratch,
                    )?;
                    if let Some(m) = &sp.deepstack {
                        let slot = deepstack_slot(arch, i - 1).unwrap();
                        run_merger(be, m, blob, md, 1 + slot)?;
                    }
                }
                VisionBlockSpec::Merger(m) => run_merger(be, m, blob, d, 0)?,
            }
            Ok(())
        })?;

        let all = ws.download_vec::<f32>(off_out_f32, (slots + 1) * tokens * out_d)?;
        let mut parts = all.chunks_exact(tokens * out_d).map(<[f32]>::to_vec);
        let merged = parts.next().unwrap();
        Ok(VisionTowerOutput {
            tokens,
            width: out_d,
            merged,
            deepstack: parts.collect(),
        })
    }
}

impl ParkableStage for Qwen3VlVisionTower {
    fn stage_name(&self) -> &str {
        "qwen3_vl_vision_tower"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = self.ws.release()? + self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let restored = self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(restored)
    }
}

/// Rounds `values` to 16-bit floats, as rows the language model reads.
pub(crate) fn to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        out.extend_from_slice(&bf16::from_f32(*v).to_bits().to_le_bytes());
    }
    out
}
