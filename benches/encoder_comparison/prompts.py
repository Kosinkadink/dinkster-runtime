"""Write the prompts of the encoder comparison, with stock ComfyUI's tokenizers.

Each case is a set of prompts that differ in one word and tokenize to the same number of
tokens, so repeated encodes of a case do the same work on changed text. A Flux case is
sized by its T5 tokens, a MiniMax-H3 case by its Qwen3-VL tokens. The stock token ids of
every prompt are written beside it, for the native side to be held to.

    python prompts.py --out prompts.json

Run it with stock ComfyUI on the path and no device visible; it loads no model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WORDS = ("red", "blue", "green", "black", "white", "gold", "pink", "gray", "brown",
         "silver", "purple", "orange", "yellow", "dark", "bright", "pale")
SENTENCES = (
    "A {w} lighthouse stands on a cliff at dusk while waves break on the rocks below.",
    "Gulls turn over the water and a small boat rides the swell near the shore.",
    "The keeper climbs the iron stairs with a lantern and looks out toward the horizon.",
    "Wind moves the grass along the path and the first stars show above the sea.",
    "Far out a ship answers the light with a single slow flash before the fog closes in.",
    "Inside the tower the lamp turns behind thick glass and throws a beam across the bay.",
    "Rain begins to fall on the slate roof and runs down the white wall in thin lines.",
    "By morning the storm has passed and the cliff is quiet under a clear cold sky.",
)
VARIANTS = 8


def flux_counts(tokenizer, text: str) -> tuple[int, int, int]:
    """T5 tokens of the prompt itself, T5 rows the encoder is given, CLIP-L chunks."""
    tokens = tokenizer.tokenize_with_weights(text)
    t5 = [token for chunk in tokens["t5xxl"] for token in chunk]
    own = sum(1 for token in t5 if token[0] != 0)
    return own, len(t5), len(tokens["l"])


def qwen_ids(tokenizer, text: str) -> list[int]:
    tokens = tokenizer.tokenize_with_weights(text)
    (chunks,) = tokens.values()
    return [int(token[0]) for chunk in chunks for token in chunk]


def sized(count, target: int) -> str:
    """The longest run of the sentences, cut at a word, whose count is at most `target`."""
    words = " ".join(SENTENCES * 12).split()
    low, high = 1, len(words)
    while low < high:
        middle = (low + high + 1) // 2
        if count(" ".join(words[:middle]).format(w=WORDS[0])) <= target:
            low = middle
        else:
            high = middle - 1
    return " ".join(words[:low])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import comfy.cli_args

    # Tokenizers only: keep ComfyUI's device setup off the GPU.
    comfy.cli_args.args.cpu = True
    import comfy.text_encoders.flux
    import comfy.text_encoders.minimax

    flux = comfy.text_encoders.flux.FluxTokenizer()
    minimax = comfy.text_encoders.minimax.MiniMaxH3Tokenizer()
    cases: dict[str, dict[str, object]] = {"flux": {}, "minimax": {}}
    for target in (16, 384):
        template = sized(lambda text: flux_counts(flux, text)[0], target)
        seen = [(word, flux_counts(flux, template.format(w=word))) for word in WORDS]
        kept = [word for word, counts in seen if counts == seen[0][1]][:VARIANTS]
        assert len(kept) == VARIANTS, seen
        own, rows, chunks = seen[0][1]
        cases["flux"][f"t5_{own}"] = {
            "prompts": [template.format(w=word) for word in kept],
            "t5_own_tokens": own, "t5_rows": rows, "clip_l_chunks": chunks,
        }
    for target in (64, 512):
        template = sized(lambda text: len(qwen_ids(minimax, text)), target)
        seen = [(word, qwen_ids(minimax, template.format(w=word))) for word in WORDS]
        kept = [(word, ids) for word, ids in seen if len(ids) == len(seen[0][1])][:VARIANTS]
        assert len(kept) == VARIANTS, [(word, len(ids)) for word, ids in seen]
        cases["minimax"][f"qwen_{len(seen[0][1])}"] = {
            "prompts": [template.format(w=word) for word, _ in kept],
            "token_ids": [ids for _, ids in kept],
            "tokens": len(seen[0][1]),
        }
    args.out.write_text(json.dumps(cases, indent=1))
    for family, sets in cases.items():
        for name, case in sets.items():
            print(family, name, {key: value for key, value in case.items()
                                 if key not in ("prompts", "token_ids")},
                  repr(case["prompts"][0][:70]))


if __name__ == "__main__":
    main()
