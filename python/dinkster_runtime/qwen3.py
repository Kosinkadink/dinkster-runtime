"""Single-turn Qwen3 text generation for Dinkster's Generate Text node."""

import json
from threading import Lock

from .patcher import DinksterBackend, DinksterLlmEngine


class Qwen3TextEncoder:
    """Keep the three asset grants with the resident decoder across graph runs."""

    def __init__(self, *, weights, config, tokenizer):
        from tokenizers import Tokenizer

        self._assets = (weights, config, tokenizer)
        if json.loads(config.read_bytes()).get("model_type") != "qwen3":
            raise ValueError("Expected a Qwen3 text model")
        self.tokenizer = Tokenizer.from_buffer(tokenizer.read_bytes())
        self.stop_ids = {self.tokenizer.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")}
        if None in self.stop_ids or self.tokenizer.token_to_id("<|im_start|>") is None:
            raise ValueError("Missing Qwen3 chat tokens")
        # The native handle reuses the same KV cache and scratch space across calls.
        self._lock = Lock()
        self.engine = DinksterLlmEngine(DinksterBackend(), weights.local_path())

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
        with self._lock:
            # The loader can be a cache hit after a mount was revoked or edited.
            for asset in self._assets:
                asset.local_path()
            ids, _ = self.engine.generate(
                [token for token, _ in tokens[0]], max_new_tokens=max_length, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p, seed=0 if seed is None else seed,
                min_p=min_p, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
            )
        for i, token in enumerate(ids):
            if token in self.stop_ids:
                return ids[:i]
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)
