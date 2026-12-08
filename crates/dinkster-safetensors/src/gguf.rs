//! Zero-copy GGUF v2/v3 memory-mapped archive parser & block dequantizer (`F32`, `F16`, `BF16`,
//! `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
//!
//! GGUF stores tensor dimensions innermost-first (`ne[0] = in_features, ne[1] = out_features`),
//! which has the exact same row-major byte order in memory as PyTorch/Safetensors `[out_features, in_features]`.
//! Reversing `ne[0..n_dims]` into `TensorMeta::shape` makes GGUF checkpoints 100% transparent
//! to every `dinkster-models` and `dinkster-nn` loader.

use crate::TensorMeta;
use anyhow::{bail, Context, Result};
use dinkster_hal::DType;
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I16: u32 = 25;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_BF16: u32 = 30;

/// Returns `(block_elems, block_bytes)` for a supported `ggml_type`.
pub fn ggml_type_block_info(ggml_type: u32) -> Result<(usize, usize)> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 => Ok((1, 2)),
        GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_I8 => Ok((1, 1)),
        GGML_TYPE_I16 => Ok((1, 2)),
        GGML_TYPE_I32 => Ok((1, 4)),
        GGML_TYPE_Q4_0 => Ok((32, 18)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q2_K => Ok((256, 84)),
        GGML_TYPE_Q3_K => Ok((256, 110)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        other => bail!("Unsupported GGUF ggml_type={other}"),
    }
}

pub fn is_quantized_ggml_type(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        GGML_TYPE_Q4_0
            | GGML_TYPE_Q4_1
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q5_1
            | GGML_TYPE_Q8_0
            | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q6_K
    )
}

pub struct ParsedGguf {
    pub data_offset: usize,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, TensorMeta>,
    pub ggml_types: HashMap<String, u32>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .context("GGUF cursor overflow")?;
        if end > self.buf.len() {
            bail!("Unexpected EOF parsing GGUF header at offset {}", self.pos);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_gguf_value_as_string(cur: &mut Cursor<'_>, vtype: u32) -> Result<Option<String>> {
    match vtype {
        0 => Ok(Some(cur.u8()?.to_string())),
        1 => Ok(Some((cur.u8()? as i8).to_string())),
        2 => Ok(Some(cur.u16()?.to_string())),
        3 => Ok(Some((cur.u16()? as i16).to_string())),
        4 => Ok(Some(cur.u32()?.to_string())),
        5 => Ok(Some((cur.u32()? as i32).to_string())),
        6 => Ok(Some(cur.f32()?.to_string())),
        7 => Ok(Some((cur.u8()? != 0).to_string())),
        8 => Ok(Some(cur.string()?)),
        9 => {
            let elem_t = cur.u32()?;
            let len = cur.u64()? as usize;
            for _ in 0..len {
                let _ = read_gguf_value_as_string(cur, elem_t)?;
            }
            Ok(None)
        }
        10 => Ok(Some(cur.u64()?.to_string())),
        11 => Ok(Some((cur.u64()? as i64).to_string())),
        12 => Ok(Some(cur.f64()?.to_string())),
        other => bail!("Unsupported GGUF metadata value type {other}"),
    }
}

pub fn parse_gguf_mmap(path: &Path, mmap: &[u8]) -> Result<ParsedGguf> {
    let mut cur = Cursor::new(mmap);
    let magic = cur.take(4)?;
    if magic != b"GGUF" {
        bail!("Invalid GGUF magic in {}", path.display());
    }
    let version = cur.u32()?;
    if version != 2 && version != 3 {
        bail!(
            "Unsupported GGUF version {version} in {} (expected 2 or 3)",
            path.display()
        );
    }
    let n_tensors = cur.u64()? as usize;
    let n_kv = cur.u64()? as usize;

    let mut metadata = HashMap::with_capacity(n_kv + 2);
    metadata.insert("__format__".to_string(), "gguf".to_string());
    let mut alignment: usize = 32;

    for _ in 0..n_kv {
        let key = cur.string()?;
        let vtype = cur.u32()?;
        if let Some(val_str) = read_gguf_value_as_string(&mut cur, vtype)? {
            if key == "general.alignment" {
                if let Ok(a) = val_str.parse::<usize>() {
                    if a > 0 && a.is_power_of_two() {
                        alignment = a;
                    }
                }
            }
            metadata.insert(key, val_str);
        }
    }

    struct RawEntry {
        name: String,
        shape: Vec<usize>,
        ggml_type: u32,
        rel_off: usize,
        byte_len: usize,
    }

    let mut entries = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = cur.string()?;
        let n_dims = cur.u32()? as usize;
        let mut ne = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            ne.push(cur.u64()? as usize);
        }
        let ggml_type = cur.u32()?;
        let rel_off = cur.u64()? as usize;

        let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)
            .with_context(|| format!("Tensor '{name}' in {}", path.display()))?;
        let inner = ne.first().copied().unwrap_or(1);
        if inner % blk_elems != 0 {
            bail!(
                "GGUF tensor '{name}' inner dim {inner} not divisible by block size {blk_elems} (type={ggml_type})"
            );
        }
        let outer_prod: usize = if ne.len() > 1 {
            ne[1..].iter().copied().product()
        } else {
            1
        };
        let byte_len = outer_prod * (inner / blk_elems) * blk_bytes;
        let mut shape = ne;
        shape.reverse();
        entries.push(RawEntry {
            name,
            shape,
            ggml_type,
            rel_off,
            byte_len,
        });
    }

    let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
    let mut tensors = HashMap::with_capacity(n_tensors);
    let mut ggml_types = HashMap::with_capacity(n_tensors);

    for e in entries {
        let end = e
            .rel_off
            .checked_add(e.byte_len)
            .context("GGUF tensor end overflow")?;
        if data_offset + end > mmap.len() {
            bail!(
                "GGUF tensor '{}' out of bounds ({}..{} > {}) in {}",
                e.name,
                data_offset + e.rel_off,
                data_offset + end,
                mmap.len(),
                path.display()
            );
        }
        let dtype = match e.ggml_type {
            GGML_TYPE_F32 => DType::F32,
            GGML_TYPE_F16 => DType::F16,
            GGML_TYPE_BF16 => DType::BF16,
            GGML_TYPE_I8 => DType::I8,
            GGML_TYPE_I32 => DType::I32,
            _ => DType::U8,
        };
        if is_quantized_ggml_type(e.ggml_type) {
            ggml_types.insert(e.name.clone(), e.ggml_type);
        }
        tensors.insert(
            e.name.clone(),
            TensorMeta {
                name: e.name,
                dtype,
                shape: e.shape,
                data_start: e.rel_off,
                data_end: end,
            },
        );
    }

    Ok(ParsedGguf {
        data_offset,
        metadata,
        tensors,
        ggml_types,
    })
}

#[inline]
fn f16_le(b0: u8, b1: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([b0, b1])).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_one_block_f32(ggml_type: u32, blk: &[u8], out: &mut [f32]) {
    match ggml_type {
        GGML_TYPE_Q8_0 => {
            let d = f16_le(blk[0], blk[1]);
            for i in 0..32 {
                out[i] = (blk[2 + i] as i8 as f32) * d;
            }
        }
        GGML_TYPE_Q4_0 => {
            let d = f16_le(blk[0], blk[1]);
            for j in 0..16 {
                let x0 = (blk[2 + j] & 0x0F) as i32 - 8;
                let x1 = (blk[2 + j] >> 4) as i32 - 8;
                out[j] = (x0 as f32) * d;
                out[j + 16] = (x1 as f32) * d;
            }
        }
        GGML_TYPE_Q4_1 => {
            let d = f16_le(blk[0], blk[1]);
            let m = f16_le(blk[2], blk[3]);
            for j in 0..16 {
                let x0 = (blk[4 + j] & 0x0F) as f32;
                let x1 = (blk[4 + j] >> 4) as f32;
                out[j] = x0 * d + m;
                out[j + 16] = x1 * d + m;
            }
        }
        GGML_TYPE_Q5_0 => {
            let d = f16_le(blk[0], blk[1]);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as i32;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                let x0 = ((blk[6 + j] & 0x0F) as i32 | xh0) - 16;
                let x1 = ((blk[6 + j] >> 4) as i32 | xh1) - 16;
                out[j] = (x0 as f32) * d;
                out[j + 16] = (x1 as f32) * d;
            }
        }
        GGML_TYPE_Q5_1 => {
            let d = f16_le(blk[0], blk[1]);
            let m = f16_le(blk[2], blk[3]);
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as u8;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                let x0 = ((blk[8 + j] & 0x0F) | xh0) as f32;
                let x1 = ((blk[8 + j] >> 4) | xh1) as f32;
                out[j] = x0 * d + m;
                out[j + 16] = x1 * d + m;
            }
        }
        GGML_TYPE_Q4_K => {
            let d = f16_le(blk[0], blk[1]);
            let dmin = f16_le(blk[2], blk[3]);
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let q_off = chunk * 32;
                let o_off = chunk * 64;
                for l in 0..32 {
                    out[o_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
                    out[o_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
                }
                is += 2;
            }
        }
        GGML_TYPE_Q5_K => {
            let d = f16_le(blk[0], blk[1]);
            let dmin = f16_le(blk[2], blk[3]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut is = 0usize;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let q_off = chunk * 32;
                let o_off = chunk * 64;
                for l in 0..32 {
                    let h1 = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                    let h2 = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                    out[o_off + l] = d1 * (((qs[q_off + l] & 0x0F) as f32) + h1) - min1;
                    out[o_off + 32 + l] = d2 * (((qs[q_off + l] >> 4) as f32) + h2) - min2;
                }
                is += 2;
                u1 = u1.wrapping_shl(2);
                u2 = u2.wrapping_shl(2);
            }
        }
        GGML_TYPE_Q6_K => {
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..208];
            let d = f16_le(blk[208], blk[209]);
            for n in 0..2 {
                let ql_b = &ql[n * 64..(n + 1) * 64];
                let qh_b = &qh[n * 32..(n + 1) * 32];
                let sc_b = &scales[n * 8..(n + 1) * 8];
                let o_b = &mut out[n * 128..(n + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql_b[l] & 0x0F) | ((qh_b[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4)) as i32 - 32;
                    o_b[l] = d * (sc_b[is] as i8 as f32) * (q1 as f32);
                    o_b[l + 32] = d * (sc_b[is + 2] as i8 as f32) * (q2 as f32);
                    o_b[l + 64] = d * (sc_b[is + 4] as i8 as f32) * (q3 as f32);
                    o_b[l + 96] = d * (sc_b[is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
        _ => {}
    }
}

pub fn dequantize_gguf_to_f32(ggml_type: u32, raw: &[u8], numel: usize) -> Result<Vec<f32>> {
    let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
    let n_blocks = numel / blk_elems;
    if raw.len() != n_blocks * blk_bytes {
        bail!(
            "dequantize_gguf_to_f32(type={ggml_type}): raw len {} != {}",
            raw.len(),
            n_blocks * blk_bytes
        );
    }
    if !matches!(
        ggml_type,
        GGML_TYPE_Q8_0
            | GGML_TYPE_Q4_0
            | GGML_TYPE_Q4_1
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q5_1
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q6_K
    ) {
        bail!("CPU dequantization not implemented for GGUF ggml_type={ggml_type}");
    }
    let mut dst = vec![0.0f32; numel];
    if n_blocks >= 256 {
        dst.par_chunks_mut(blk_elems * 64)
            .zip(raw.par_chunks(blk_bytes * 64))
            .for_each(|(d_chunk, s_chunk)| {
                for (d_blk, s_blk) in d_chunk
                    .chunks_exact_mut(blk_elems)
                    .zip(s_chunk.chunks_exact(blk_bytes))
                {
                    dequant_one_block_f32(ggml_type, s_blk, d_blk);
                }
            });
    } else {
        for (d_blk, s_blk) in dst
            .chunks_exact_mut(blk_elems)
            .zip(raw.chunks_exact(blk_bytes))
        {
            dequant_one_block_f32(ggml_type, s_blk, d_blk);
        }
    }
    Ok(dst)
}

pub fn write_gguf_bf16_into(ggml_type: u32, raw: &[u8], numel: usize, dst: &mut [u8]) -> Result<()> {
    if dst.len() != numel * 2 {
        bail!(
            "write_gguf_bf16_into: dst len {} != {}",
            dst.len(),
            numel * 2
        );
    }
    let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
    let n_blocks = numel / blk_elems;
    if raw.len() != n_blocks * blk_bytes {
        bail!(
            "write_gguf_bf16_into(type={ggml_type}): raw len {} != {}",
            raw.len(),
            n_blocks * blk_bytes
        );
    }
    dst.par_chunks_mut(blk_elems * 2 * 64)
        .zip(raw.par_chunks(blk_bytes * 64))
        .for_each(|(d_chunk, s_chunk)| {
            let mut tmp = [0.0f32; 256];
            for (d_blk, s_blk) in d_chunk
                .chunks_exact_mut(blk_elems * 2)
                .zip(s_chunk.chunks_exact(blk_bytes))
            {
                dequant_one_block_f32(ggml_type, s_blk, &mut tmp[..blk_elems]);
                for (dc, &fv) in d_blk.chunks_exact_mut(2).zip(tmp[..blk_elems].iter()) {
                    dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                }
            }
        });
    Ok(())
}
