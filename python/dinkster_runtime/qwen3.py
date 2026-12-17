"""Single-turn Qwen3 text generation for Dinkster's Generate Text node."""

import json
from pathlib import Path
from threading import Lock

from .patcher import DinksterBackend, DinksterLlmEngine


class Qwen3TextEncoder:
    """Load a local Qwen3 model directory on a caller-owned backend."""

    def __init__(self, backend: DinksterBackend, directory: str | Path):
        from tokenizers import Tokenizer

        root = Path(directory)
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "qwen3":
            raise ValueError("Expected a Qwen3 text model")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.stop_ids = {self.tokenizer.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")}
        if None in self.stop_ids or self.tokenizer.token_to_id("<|im_start|>") is None:
            raise ValueError("Missing Qwen3 chat tokens")
        # The native handle reuses the same KV cache and scratch space across calls.
        self._lock = Lock()
        self.engine = DinksterLlmEngine(backend, root / "model.safetensors")

    def close(self):
        with self._lock:
            self.engine.close()

    def tokenize(self, prompt, *, skip_template, thinking, system_prompt, image, audio, video, min_length):
        if any(x is not None for x in (image, audio, video)):
            raise ValueError("Qwen3 text models do not accept image, audio or video inputs")
        if not skip_template:
            prefix = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
            prompt = f"{prefix}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            if not thinking:
                prompt += "<think>\n\n</think>\n\n"
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) < min_length:
            raise ValueError("Qwen3 needs a nonempty prompt")
        return [[(token, 1.0) for token in ids]]

    def generate(self, tokens, *, do_sample, max_length, temperature, top_k, top_p, min_p,
                 repetition_penalty, presence_penalty, seed, mtp):
        if mtp not in (True, False):
            raise ValueError("Qwen3 does not support an explicit MTP depth")
        if min_p or repetition_penalty != 1.0 or presence_penalty:
            raise ValueError("Native Qwen3 requires min_p=0, repetition_penalty=1 and presence_penalty=0")
        with self._lock:
            ids, _ = self.engine.generate(
                [token for token, _ in tokens[0]], max_new_tokens=max_length, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p, seed=0 if seed is None else seed,
            )
        for i, token in enumerate(ids):
            if token in self.stop_ids:
                return ids[:i]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)
