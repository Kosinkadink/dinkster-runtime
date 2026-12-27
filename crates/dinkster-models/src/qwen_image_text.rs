//! Qwen-Image text conditioning: the Qwen2.5-VL language model over a prompt in the
//! model's chat template, as ComfyUI's `QwenImageTEModel` encodes it.
//!
//! The decoder layers are the ones `Qwen3VlEncoder` runs for every Qwen language model.
//! This adds what Qwen-Image asks of them: the template around the prompt, the final norm
//! over the last layer, and the removal of the template's rows from the result.

use crate::text_encoder_group::{EncoderDispatch, EncoderMethod, QwenEncoderGroup};
use crate::text_encoders::discover_tokenizer_dir;
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{CudaBackend, HostWeightOwner};
use dinkster_safetensors::SafetensorsFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

/// Width of one row of Qwen2.5-VL 7B states.
pub const QWEN_IMAGE_TEXT_WIDTH: usize = 3584;

const RMS_EPS: f32 = 1e-6;
const IM_START: i64 = 151644;
const USER: i64 = 872;
const NEWLINE: i64 = 198;
/// The last token the Qwen2.5 tokenizer adds to the shared Qwen vocabulary.
const LAST_QWEN25_ADDED_TOKEN: u64 = 151668;

/// The system turn ComfyUI puts around a text-to-image prompt
/// (`QwenImageTokenizer.llama_template`).
const TEMPLATE: (&str, &str) = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, \
     quantity, text, spatial relationships of the objects and background:<|im_end|>\n\
     <|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n",
);

/// The Qwen2.5 tokenizer with Qwen-Image's prompt template.
pub struct QwenImageTokenizer {
    inner: Tokenizer,
}

impl QwenImageTokenizer {
    pub fn auto_discover() -> Result<Self> {
        let dir = discover_tokenizer_dir()
            .context("Could not auto-discover `assets/tokenizer`; set DK_TOKENIZER_DIR")?;
        Self::from_file(dir.join("tokenizer.json"))
    }

    /// Reads a Qwen `tokenizer.json`. Qwen tokenizers share one vocabulary and differ in
    /// the tokens added after it; the ones Qwen2.5 does not have are left out, so text
    /// that spells one of them is split as Qwen2.5 splits it.
    pub fn from_file(tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        let path = tokenizer_json.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read tokenizer {}", path.display()))?;
        let mut json: serde_json::Value = serde_json::from_str(&text)
            .with_context(|| format!("Failed to parse tokenizer {}", path.display()))?;
        if let Some(added) = json
            .get_mut("added_tokens")
            .and_then(|added| added.as_array_mut())
        {
            added.retain(|token| {
                token
                    .get("id")
                    .and_then(|id| id.as_u64())
                    .is_some_and(|id| id <= LAST_QWEN25_ADDED_TOKEN)
            });
        }
        let inner = Tokenizer::from_bytes(serde_json::to_vec(&json)?)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    /// The tokens of `prompt` in the template, and how many of them the template's
    /// opening takes: the rows `QwenImageTEModel.encode_token_weights` removes. A prompt
    /// that opens a turn itself is encoded as written. A textual inversion named in the
    /// prompt is not looked up: its name is tokenized as text.
    pub fn tokenize(&self, prompt: &str) -> Result<(Vec<i64>, usize)> {
        let text =
            if prompt.starts_with("<|im_start|>") || prompt.starts_with("<|start_header_id|>") {
                prompt.to_string()
            } else {
                format!("{}{prompt}{}", TEMPLATE.0, TEMPLATE.1)
            };
        // ComfyUI reads `\(` and `\)` as the brackets themselves, also where it applies no
        // prompt weights.
        let text = text.replace("\\(", "(").replace("\\)", ")");
        let mut ids = Vec::new();
        for piece in embedding_pieces(&text) {
            let encoded = self
                .inner
                .encode(piece, false)
                .map_err(|e| anyhow::anyhow!("Tokenizer encode failed: {e}"))?;
            ids.extend(encoded.get_ids().iter().map(|&id| i64::from(id)));
        }
        ensure!(!ids.is_empty(), "The prompt has no tokens");
        let rows = template_rows(&ids);
        Ok((ids, rows))
    }
}

/// `text` cut before every `embedding:` that follows white space, as ComfyUI cuts a
/// prompt before it tokenizes each piece on its own.
fn embedding_pieces(text: &str) -> Vec<&str> {
    const IDENTIFIER: &str = "embedding:";
    let mut pieces = Vec::new();
    let mut start = 0;
    for (at, _) in text.match_indices(IDENTIFIER) {
        let follows_space = text[..at]
            .chars()
            .next_back()
            .is_some_and(char::is_whitespace);
        if follows_space && at > start {
            pieces.push(&text[start..at]);
            start = at;
        }
    }
    pieces.push(&text[start..]);
    pieces
}

/// Rows of the states that belong to the template's opening, found as ComfyUI finds
/// them: everything before the second turn, or the only one, and the `user` and line
/// break that open it. States with no turn keep their last row alone.
fn template_rows(ids: &[i64]) -> usize {
    let turn = ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id == IM_START)
        .map(|(index, _)| index)
        .take(2)
        .last();
    let after = turn.map_or(0, |turn| turn + 1);
    if ids.len() > after + 2 && ids[after] == USER && ids[after + 1] == NEWLINE {
        after + 2
    } else {
        turn.unwrap_or(ids.len() - 1)
    }
}

/// The Qwen2.5-VL language model as Qwen-Image's text encoder.
pub struct QwenImageTextEncoder {
    encoder: QwenEncoderGroup,
    /// Weight of the RMS norm over the last layer's states.
    final_norm: Vec<f32>,
}

impl QwenImageTextEncoder {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_on(std::slice::from_ref(backend), EncoderMethod::Whole, ckpt_path)
    }

    /// Loads the language model on `backends` by `method`: whole on one, or as the
    /// stages of a pipeline or the ranks of a tensor parallel workgroup on several.
    pub fn load_on(
        backends: &[Arc<CudaBackend>],
        method: EncoderMethod,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let final_norm = {
            let st = SafetensorsFile::open(path)?;
            let arch = crate::qwen3_vl::QwenEncoderArch::detect(&st)?;
            if arch.hidden_size != QWEN_IMAGE_TEXT_WIDTH || arch.has_qk_norm {
                bail!(
                    "Expected a Qwen2.5-VL 7B text encoder, found a model of width {}{}",
                    arch.hidden_size,
                    if arch.has_qk_norm {
                        " with a norm on its queries and keys"
                    } else {
                        ""
                    }
                );
            }
            st.read_f32_vec(&format!("{}norm.weight", arch.key_prefix))?
        };
        ensure!(
            final_norm.len() == QWEN_IMAGE_TEXT_WIDTH,
            "Expected a final norm of {QWEN_IMAGE_TEXT_WIDTH} weights"
        );
        Ok(Self {
            encoder: QwenEncoderGroup::load(backends, method, path, true)?,
            final_norm,
        })
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.encoder.host_weight_owners()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.encoder.mapped_vmm_bytes()
    }

    /// Device bytes each of the model's parts holds, in the order of its devices.
    pub fn mapped_bytes_by_part(&self) -> Vec<usize> {
        self.encoder.mapped_bytes_by_part()
    }

    /// What the model runs as.
    pub fn dispatch(&self) -> EncoderDispatch {
        self.encoder.dispatch()
    }

    pub fn is_parked(&self) -> bool {
        self.encoder.is_parked()
    }

    pub fn park_to_host(&mut self) -> Result<usize> {
        self.encoder.park_to_host()
    }

    /// The `[ids.len() - template_rows, QWEN_IMAGE_TEXT_WIDTH]` states of a tokenized
    /// prompt: the last layer's states under the final norm, without the template's rows.
    pub fn encode(&mut self, ids: &[i64], template_rows: usize) -> Result<Vec<f32>> {
        ensure!(
            template_rows < ids.len(),
            "The prompt has no rows beyond its template"
        );
        let tags = vec![1i64; ids.len()];
        let states = self.encoder.encode(ids, &tags)?.hidden_states;
        let width = QWEN_IMAGE_TEXT_WIDTH;
        ensure!(
            states.len() == ids.len() * width,
            "Unexpected text state shape"
        );
        let mut kept = states[template_rows * width..].to_vec();
        let weight = &self.final_norm;
        kept.par_chunks_exact_mut(width).for_each(|row| {
            let mean_square = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / width as f64;
            let scale = 1.0 / (mean_square as f32 + RMS_EPS).sqrt();
            for (value, &w) in row.iter_mut().zip(weight) {
                *value = *value * scale * w;
            }
        });
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prompts tokenize to what ComfyUI's `QwenImageTokenizer` gives for them, and the
    /// rows of the template's opening are the ones `QwenImageTEModel` removes. The
    /// expected tokens are ComfyUI's at f9d2c1082613.
    #[test]
    fn prompts_tokenize_as_comfyui_tokenizes_them() {
        let tokenizer = QwenImageTokenizer::auto_discover().unwrap();
        let closing = [151645, NEWLINE, IM_START, 77091, NEWLINE];
        for (prompt, expected) in [
            ("a red fox", &[64, 2518, 38835][..]),
            ("", &[]),
            // A token only later Qwen tokenizers have is text to this one.
            ("<d>", &[90707, 29]),
            ("<think>x", &[151667, 87]),
            (
                "a \\(cat\\) (big:1.2)",
                &[64, 320, 4616, 8, 320, 16154, 25, 16, 13, 17, 8],
            ),
            (
                "\u{732b} embedding:foo bar",
                &[100472, 220, 94611, 25, 7975, 3619],
            ),
        ] {
            let (ids, rows) = tokenizer.tokenize(prompt).unwrap();
            assert_eq!(rows, 34, "{prompt}");
            assert_eq!(&ids[..3], &[IM_START, 8948, NEWLINE], "{prompt}");
            assert_eq!(&ids[rows - 3..rows], &[IM_START, USER, NEWLINE], "{prompt}");
            assert_eq!(&ids[rows..ids.len() - 5], expected, "{prompt}");
            assert_eq!(&ids[ids.len() - 5..], &closing, "{prompt}");
        }
        // A prompt that opens its own turn carries no template.
        let (own, rows) = tokenizer.tokenize("<|im_start|>user\nhello").unwrap();
        assert_eq!(
            (own.len(), &own[..3], rows),
            (4, &[IM_START, USER, NEWLINE][..], 3)
        );
    }
}
