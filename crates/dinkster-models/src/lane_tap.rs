//! Diagnostic taps of the first whole MiniMax-H3 forward of a process.
//!
//! With `DK_LANE_H3_TAPS` naming an existing directory, the first forward that runs every
//! block on one device writes what it computed there, in the format of the Python side's
//! `h3_taps.py`: one raw little-endian file per tensor and one JSON line per tensor in
//! `index.jsonl`. A tensor of one row per packed token keeps every row ahead of the target
//! video and every `VIDEO_STRIDE`th row of it, and the root mean square of each row beside
//! them. Without the variable nothing here does anything.

use std::fs::{self, OpenOptions};
use std::io::{Result, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Of the target video's rows a row tensor keeps the first of every this many.
pub(crate) const VIDEO_STRIDE: usize = 16;

static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static FORWARDS: AtomicUsize = AtomicUsize::new(0);
static TAPPING: AtomicBool = AtomicBool::new(false);
static VIDEO_START: AtomicUsize = AtomicUsize::new(0);

fn dir() -> Option<&'static PathBuf> {
    DIR.get_or_init(|| {
        std::env::var_os("DK_LANE_H3_TAPS")
            .map(PathBuf::from)
            .filter(|dir| dir.is_dir())
    })
    .as_ref()
}

/// Whether this process taps. A tapping process runs its blocks without a captured graph,
/// so a tap between two kernels reads what the first one wrote.
pub(crate) fn enabled() -> bool {
    dir().is_some()
}

/// Whether the forward running now is the tapped one.
pub(crate) fn tapping() -> bool {
    TAPPING.load(Ordering::Acquire)
}

/// Ends the tapped forward when dropped.
pub(crate) struct Forward;

impl Drop for Forward {
    fn drop(&mut self) {
        TAPPING.store(false, Ordering::Release);
    }
}

/// Counts a whole forward and makes the first one the tapped one. `video_start` is the row
/// the target video starts at.
pub(crate) fn begin_forward(video_start: usize) -> Option<Forward> {
    if !enabled() {
        return None;
    }
    let index = FORWARDS.fetch_add(1, Ordering::AcqRel);
    let _ = line(&format!("{{\"forward\": {index}}}"));
    if index != 0 {
        return None;
    }
    VIDEO_START.store(video_start, Ordering::Release);
    TAPPING.store(true, Ordering::Release);
    Some(Forward)
}

fn line(text: &str) -> Result<()> {
    let Some(dir) = dir() else { return Ok(()) };
    let mut index = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("index.jsonl"))?;
    writeln!(index, "{text}")
}

/// A JSON line of the index that is not a tensor: `fields` is the inside of an object.
pub(crate) fn note(name: &str, fields: &str) -> Result<()> {
    line(&format!("{{\"note\": \"{name}\", {fields}}}"))
}

/// `base` with a number that grows with every call, for a tensor written more than once.
pub(crate) fn numbered(base: &str) -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    format!("{base}-{}", NEXT.fetch_add(1, Ordering::AcqRel))
}

/// A JSON number, or `null` for a value JSON has no number for.
fn number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:e}")
    } else {
        "null".to_string()
    }
}

/// `values` as a JSON array.
pub(crate) fn json_f32(values: &[f32]) -> String {
    let items: Vec<String> = values.iter().map(|v| number(*v as f64)).collect();
    format!("[{}]", items.join(", "))
}

/// Sum of the 16-bit words of `bytes`, each times twice its index plus one, modulo 2^64.
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    bytes
        .chunks_exact(2)
        .enumerate()
        .fold(0u64, |sum, (i, word)| {
            let word = u16::from_le_bytes([word[0], word[1]]) as u64;
            sum.wrapping_add(word.wrapping_mul(2 * i as u64 + 1))
        })
}

fn element_bytes(dtype: &str) -> usize {
    if dtype == "bf16" {
        2
    } else {
        4
    }
}

fn sum_of_squares(dtype: &str, bytes: &[u8]) -> f64 {
    if dtype == "bf16" {
        bytes
            .chunks_exact(2)
            .map(|w| f32::from_bits((u16::from_le_bytes([w[0], w[1]]) as u32) << 16) as f64)
            .map(|v| v * v)
            .sum()
    } else if dtype == "f32" {
        bytes
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]) as f64)
            .map(|v| v * v)
            .sum()
    } else {
        0.0
    }
}

fn shape_json(shape: &[usize]) -> String {
    let items: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
    format!("[{}]", items.join(", "))
}

/// Writes a tensor whole. `dtype` is `bf16`, `f32`, `i32` or `i64`.
pub(crate) fn full(name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<()> {
    let Some(dir) = dir() else { return Ok(()) };
    fs::write(dir.join(format!("{name}.bin")), bytes)?;
    let elements = (bytes.len() / element_bytes(dtype)).max(1);
    line(&format!(
        "{{\"name\": \"{name}\", \"dtype\": \"{dtype}\", \"shape\": {}, \"kept\": \"all\", \
         \"checksum\": {}, \"rms\": {}}}",
        shape_json(shape),
        checksum(bytes),
        number((sum_of_squares(dtype, bytes) / elements as f64).sqrt()),
    ))
}

/// Writes a `[rows, width]` tensor of one row per packed token: the kept rows as
/// `<name>.bin`, every row's root mean square as `<name>.rowrms.bin` (`f32`), and in the
/// index the checksum and root mean square of all of it.
pub(crate) fn rows(name: &str, dtype: &str, width: usize, bytes: &[u8]) -> Result<()> {
    let Some(dir) = dir() else { return Ok(()) };
    let row_bytes = width * element_bytes(dtype);
    let count = bytes.len() / row_bytes;
    let video_start = VIDEO_START.load(Ordering::Acquire).min(count);
    let mut kept = Vec::new();
    let mut kept_rows = 0usize;
    let mut row_rms = Vec::with_capacity(count * 4);
    let mut total = 0.0f64;
    for (r, row) in bytes.chunks_exact(row_bytes).enumerate() {
        let squares = sum_of_squares(dtype, row);
        total += squares;
        row_rms.extend_from_slice(&((squares / width as f64).sqrt() as f32).to_le_bytes());
        if r < video_start || (r - video_start) % VIDEO_STRIDE == 0 {
            kept.extend_from_slice(row);
            kept_rows += 1;
        }
    }
    fs::write(dir.join(format!("{name}.bin")), &kept)?;
    fs::write(dir.join(format!("{name}.rowrms.bin")), &row_rms)?;
    line(&format!(
        "{{\"name\": \"{name}\", \"dtype\": \"{dtype}\", \"shape\": [{count}, {width}], \
         \"kept\": {kept_rows}, \"video_start\": {video_start}, \"video_stride\": {VIDEO_STRIDE}, \
         \"checksum\": {}, \"rms\": {}}}",
        checksum(bytes),
        number((total / (count * width).max(1) as f64).sqrt()),
    ))
}

/// `rows` for `width` elements starting at element `start` of every `row_width`-element
/// BF16 row of `bytes`.
pub(crate) fn columns(
    name: &str,
    row_width: usize,
    start: usize,
    width: usize,
    bytes: &[u8],
) -> Result<()> {
    if dir().is_none() {
        return Ok(());
    }
    let mut part = Vec::with_capacity(bytes.len() / row_width * width);
    for row in bytes.chunks_exact(row_width * 2) {
        part.extend_from_slice(&row[start * 2..(start + width) * 2]);
    }
    rows(name, "bf16", width, &part)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_weights_each_word_by_its_place() {
        // Words 1, 2, 3 at places 0, 1, 2: 1*1 + 2*3 + 3*5.
        assert_eq!(checksum(&[1, 0, 2, 0, 3, 0]), 22);
        assert_ne!(checksum(&[2, 0, 1, 0, 3, 0]), 22);
    }

    #[test]
    fn bf16_words_are_the_high_half_of_an_f32() {
        // 1.5 is 0x3FC0 in BF16.
        assert_eq!(sum_of_squares("bf16", &[0xC0, 0x3F]), 2.25);
        assert_eq!(sum_of_squares("f32", &2.0f32.to_le_bytes()), 4.0);
    }
}
