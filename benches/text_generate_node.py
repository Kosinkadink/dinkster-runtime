"""Run the first-party TextGenerate node with raw Qwen3 prompts and no torch.

Put dinkster-nodes-llm/src on PYTHONPATH and install dinkster-api and tokenizers.
Pass a model directory containing model.safetensors and tokenizer.json.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


class GreedyTextEncoder:
    """The text-only subset of the node's CLIP input, with fixed-length decoding for comparison."""

    def __init__(self, engine, tokenizer):
        self.engine = engine
        self.tokenizer = tokenizer
        self.generated = []

    def tokenize(self, prompt, *, skip_template, **options):
        assert skip_template and not any(options[k] for k in ("thinking", "system_prompt", "image", "audio", "video"))
        return [[(token, 1.0) for token in self.tokenizer.encode(prompt).ids]]

    def generate(self, tokens, *, do_sample, max_length, **options):
        assert not do_sample and not options["mtp"]
        ids = [token for token, _ in tokens[0]]
        self.generated, _ = self.engine.generate(ids, max_new_tokens=max_length)
        return self.generated

    def decode(self, ids):
        return self.tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is not None:
        raise RuntimeError("Use an environment without torch")

    from dinkster_llm import TextGenerate
    from tokenizers import Tokenizer

    from dinkster_runtime import DinksterBackend, DinksterLlmEngine

    backend = DinksterBackend()
    engine = DinksterLlmEngine(backend, args.model / "model.safetensors")
    clip = GreedyTextEncoder(engine, Tokenizer.from_file(str(args.model / "tokenizer.json")))
    for prompt in args.prompts:
        result = TextGenerate.execute(
            clip=clip, prompt=prompt, max_length=12, sampling_mode="off", use_default_template=False, mtp="off"
        )
        assert result["generated_text"] == clip.decode(clip.generated).strip()
        assert result["thinking"] == ""
        print(json.dumps({"prompt": prompt, "tokens": clip.generated, "text": result["generated_text"]}))
    engine.close()
    backend.close()


if __name__ == "__main__":
    main()
