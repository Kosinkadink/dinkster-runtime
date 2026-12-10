//! Content-addressed, version-tagged `.dkst` fast-mmap binary header index sidecar.
//!
//! Eliminates repeated multi-megabyte JSON header parsing on cold opens of `20-60 GB`
//! `.safetensors` archives while guaranteeing zero stale reads across Dinkster snapshot
//! upgrades/rollbacks (`DKST_MAGIC` + `DKST_FORMAT_VERSION` + `runtime_version` +
//! `source_size` + `source_mtime_ns` + `header_prefix_fnv1a64`).

use crate::TensorMeta;
use anyhow::{bail, Result};
use dinkster_hal::DType;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const DKST_MAGIC: [u8; 4] = *b"DKST";
pub const DKST_FORMAT_VERSION: u32 = 1;
pub const DKST_RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
pub struct DkstHeaderIndex {
    pub header_offset: usize,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, TensorMeta>,
}

/// Leading bytes of a checkpoint that its fingerprint hashes.
pub(crate) const FINGERPRINT_PREFIX_BYTES: usize = 4096;

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn source_fingerprint(path: &Path, mmap_bytes: &[u8]) -> Result<(PathBuf, u64, u128, u64)> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = std::fs::metadata(&canon)?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let prefix_len = mmap_bytes.len().min(FINGERPRINT_PREFIX_BYTES);
    let prefix_hash = fnv1a64(&mmap_bytes[..prefix_len]);
    Ok((canon, size, mtime_ns, prefix_hash))
}

pub fn sidecar_path_for(cache_dir: &Path, canon_path: &Path, size: u64, mtime_ns: u128) -> PathBuf {
    let mut key_buf = Vec::with_capacity(128);
    key_buf.extend_from_slice(DKST_RUNTIME_VERSION.as_bytes());
    key_buf.push(0);
    key_buf.extend_from_slice(canon_path.to_string_lossy().as_bytes());
    key_buf.push(0);
    key_buf.extend_from_slice(&size.to_le_bytes());
    key_buf.extend_from_slice(&mtime_ns.to_le_bytes());
    let digest = fnv1a64(&key_buf);
    let stem = canon_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("archive");
    let clean_stem: String = stem
        .chars()
        .take(40)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    cache_dir.join(format!("{clean_stem}-{digest:016x}.dkst"))
}

fn dtype_to_tag(dt: DType) -> u8 {
    match dt {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I8 => 3,
        DType::U8 => 4,
        DType::I32 => 5,
        DType::F8E4M3 => 6,
    }
}

fn tag_to_dtype(tag: u8) -> Result<DType> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::BF16),
        3 => Ok(DType::I8),
        4 => Ok(DType::U8),
        5 => Ok(DType::I32),
        6 => Ok(DType::F8E4M3),
        other => bail!("Invalid DKST dtype tag {other}"),
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn read_u32(buf: &[u8], cur: &mut usize) -> Result<u32> {
    if *cur + 4 > buf.len() {
        bail!("Truncated DKST u32");
    }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cur: &mut usize) -> Result<u64> {
    if *cur + 8 > buf.len() {
        bail!("Truncated DKST u64");
    }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_u128(buf: &[u8], cur: &mut usize) -> Result<u128> {
    if *cur + 16 > buf.len() {
        bail!("Truncated DKST u128");
    }
    let v = u128::from_le_bytes(buf[*cur..*cur + 16].try_into().unwrap());
    *cur += 16;
    Ok(v)
}

fn read_str<'a>(buf: &'a [u8], cur: &mut usize) -> Result<&'a str> {
    let len = read_u32(buf, cur)? as usize;
    if *cur + len > buf.len() {
        bail!("Truncated DKST string");
    }
    let s = std::str::from_utf8(&buf[*cur..*cur + len])?;
    *cur += len;
    Ok(s)
}

pub fn write_dkst_sidecar_atomic(
    sidecar_path: &Path,
    canon_source_path: &Path,
    source_size: u64,
    source_mtime_ns: u128,
    prefix_hash: u64,
    header_offset: usize,
    metadata: &HashMap<String, String>,
    tensors: &HashMap<String, TensorMeta>,
) -> Result<()> {
    if let Some(parent) = sidecar_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut buf = Vec::with_capacity(128 + tensors.len() * 64);
    buf.extend_from_slice(&DKST_MAGIC);
    buf.extend_from_slice(&DKST_FORMAT_VERSION.to_le_bytes());
    push_str(&mut buf, DKST_RUNTIME_VERSION);
    push_str(&mut buf, &canon_source_path.to_string_lossy());
    buf.extend_from_slice(&source_size.to_le_bytes());
    buf.extend_from_slice(&source_mtime_ns.to_le_bytes());
    buf.extend_from_slice(&prefix_hash.to_le_bytes());
    buf.extend_from_slice(&(header_offset as u64).to_le_bytes());

    buf.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
    for (k, v) in metadata {
        push_str(&mut buf, k);
        push_str(&mut buf, v);
    }

    buf.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for m in tensors.values() {
        push_str(&mut buf, &m.name);
        buf.push(dtype_to_tag(m.dtype));
        buf.extend_from_slice(&(m.shape.len() as u32).to_le_bytes());
        for &d in &m.shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(m.data_start as u64).to_le_bytes());
        buf.extend_from_slice(&(m.data_end as u64).to_le_bytes());
    }

    let tmp = sidecar_path.with_extension(format!("dkst.tmp.{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&buf)?;
        f.flush()?;
    }
    std::fs::rename(&tmp, sidecar_path)?;
    Ok(())
}

pub fn try_read_dkst_sidecar(
    sidecar_path: &Path,
    canon_source_path: &Path,
    source_size: u64,
    source_mtime_ns: u128,
    prefix_hash: u64,
    mmap_total_len: usize,
) -> Option<DkstHeaderIndex> {
    let raw = std::fs::read(sidecar_path).ok()?;
    parse_dkst_bytes(
        &raw,
        canon_source_path,
        source_size,
        source_mtime_ns,
        prefix_hash,
        mmap_total_len,
    )
    .ok()
}

fn parse_dkst_bytes(
    raw: &[u8],
    canon_source_path: &Path,
    source_size: u64,
    source_mtime_ns: u128,
    prefix_hash: u64,
    mmap_total_len: usize,
) -> Result<DkstHeaderIndex> {
    if raw.len() < 16 || raw[0..4] != DKST_MAGIC {
        bail!("Invalid DKST magic");
    }
    let mut cur = 4usize;
    let ver = read_u32(raw, &mut cur)?;
    if ver != DKST_FORMAT_VERSION {
        bail!("DKST format version mismatch: {ver} != {DKST_FORMAT_VERSION}");
    }
    let rt_ver = read_str(raw, &mut cur)?;
    if rt_ver != DKST_RUNTIME_VERSION {
        bail!("DKST runtime version mismatch: {rt_ver} != {DKST_RUNTIME_VERSION}");
    }
    let src_path = read_str(raw, &mut cur)?;
    if src_path != canon_source_path.to_string_lossy() {
        bail!("DKST source path mismatch");
    }
    let sz = read_u64(raw, &mut cur)?;
    let mt = read_u128(raw, &mut cur)?;
    let ph = read_u64(raw, &mut cur)?;
    if sz != source_size || mt != source_mtime_ns || ph != prefix_hash {
        bail!("DKST source fingerprint mismatch");
    }
    let header_offset = usize::try_from(read_u64(raw, &mut cur)?)?;
    if header_offset > mmap_total_len {
        bail!("DKST header_offset out of bounds");
    }
    let payload_len = mmap_total_len - header_offset;

    let n_meta = read_u32(raw, &mut cur)? as usize;
    let mut metadata = HashMap::with_capacity(n_meta.min(4096));
    for _ in 0..n_meta {
        let k = read_str(raw, &mut cur)?.to_string();
        let v = read_str(raw, &mut cur)?.to_string();
        metadata.insert(k, v);
    }

    let n_tensors = read_u32(raw, &mut cur)? as usize;
    let mut tensors = HashMap::with_capacity(n_tensors.min(65536));
    for _ in 0..n_tensors {
        let name = read_str(raw, &mut cur)?.to_string();
        if cur >= raw.len() {
            bail!("Truncated DKST tensor dtype");
        }
        let dtype = tag_to_dtype(raw[cur])?;
        cur += 1;
        let ndim = read_u32(raw, &mut cur)? as usize;
        if ndim > 16 {
            bail!("Invalid DKST tensor rank {ndim}");
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(usize::try_from(read_u64(raw, &mut cur)?)?);
        }
        let data_start = usize::try_from(read_u64(raw, &mut cur)?)?;
        let data_end = usize::try_from(read_u64(raw, &mut cur)?)?;
        if data_start > data_end || data_end > payload_len {
            bail!("DKST tensor data_offsets out of bounds");
        }
        tensors.insert(
            name.clone(),
            TensorMeta {
                name,
                dtype,
                shape,
                data_start,
                data_end,
            },
        );
    }

    Ok(DkstHeaderIndex {
        header_offset,
        metadata,
        tensors,
    })
}
