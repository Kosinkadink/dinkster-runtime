"""Single-turn Qwen3 text generation for Dinkster's Generate Text node."""

import copy
import json


class Qwen3TextEncoder:
    """Keep the three asset grants with the resident decoder across graph runs."""

    def __init__(self, *, weights, config, tokenizer, get_engine, authorize=None):
        from tokenizers import Tokenizer

        self._assets = (weights, config, tokenizer)
        # Raises when the caller of a generation may not run this model. The encoder
        # outlives the call that loaded it, so the loader's own check does not cover
        # later callers.
        self._authorize = authorize
        if json.loads(config.read_bytes()).get("model_type") != "qwen3":
            raise ValueError("Expected a Qwen3 text model")
        self.tokenizer = Tokenizer.from_buffer(tokenizer.read_bytes())
        self.stop_ids = {self.tokenizer.token_to_id(s) for s in ("<|im_end|>", "<|endoftext|>")}
        if None in self.stop_ids or self.tokenizer.token_to_id("<|im_start|>") is None:
            raise ValueError("Missing Qwen3 chat tokens")
        self.engine = get_engine()
        self._dinkster_resident_refs = (self.engine,)

    def with_execution_preferences(self, **preferences):
        """This model for a caller that asked how its engine is laid out: the same
        tokenizer and assets over the engine its `with_execution_preferences` returns,
        held as the resident this one is."""
        other = copy.copy(self)
        other.engine = self.engine.with_execution_preferences(**preferences)
        other._dinkster_resident_owner = getattr(self, "_dinkster_resident_owner", self)
        return other

    def tokenize(self, prompt, *, skip_template, thinking, system_prompt, image, audio, video,
                 images, audios, videos, min_length):
        if images or audios or videos or any(x is not None for x in (image, audio, video)):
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
                 repetition_penalty, presence_penalty, seed, mtp, state):
        # A resident snapshot can have tensors=None until it is read back.
        if state.metadata or state.tensors != {} or state.patcher is not None:
            raise ValueError("Qwen3 single-turn generation requires an empty model state")
        if mtp not in (True, False):
            raise ValueError("Qwen3 does not support an explicit MTP depth")
        if self._authorize is not None:
            self._authorize()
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
