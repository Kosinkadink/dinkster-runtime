"""Compare saved MiniMax-H3 text conditionings row by row with stock ComfyUI's.

`stock.py --save` and `native.py --save` write each prompt's conditioning as float32
rows of 5120. For each `name=dir` this prints, against `--reference`:

- whether any row agrees better with the reference's neighbouring row than with its
  own, which a shifted or misplaced row would show;
- the ratio of row norms;
- the rows whose cosine is under 0.99, how many of them another encoder shares, and
  for `--prompt` where they sit in the sequence, which tokens they are and how often
  those tokens occur in the prompt;
- the relative error of each row.

    python rows.py --prompts prompts.json --reference reference \
        native=native-out control=control-bf16
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--case", default="qwen_511")
    parser.add_argument("--prompt", type=int, default=3)
    parser.add_argument("others", nargs="+", metavar="NAME=DIR")
    args = parser.parse_args()
    case = json.loads(args.prompts.read_text())["minimax"][args.case]
    count = len(case["prompts"])

    def rows(folder: Path | str, index: int) -> np.ndarray:
        name = f"minimax-{args.case}-{index}-cond.f32"
        return np.fromfile(Path(folder) / name, "f").reshape(-1, 5120).astype(np.float64)

    low: dict[str, list[set[int]]] = {}
    out: dict[str, object] = {}
    for item in args.others:
        name, folder = item.split("=", 1)
        low[name] = []
        shifted_better, ratios, total = 0, [], 0
        for index in range(count):
            ours, stock = rows(folder, index), rows(args.reference, index)
            same = cosines(ours, stock)
            before = cosines(ours[1:], stock[:-1])
            after = cosines(ours[:-1], stock[1:])
            shifted_better += int((before > same[1:]).sum() + (after > same[:-1]).sum())
            ratios.append(np.linalg.norm(ours, axis=-1) / np.linalg.norm(stock, axis=-1))
            low[name].append(set(np.where(same < 0.99)[0].tolist()))
            total += len(same)
        ours, stock = rows(folder, args.prompt), rows(args.reference, args.prompt)
        same = cosines(ours, stock)
        error = np.linalg.norm(ours - stock, axis=-1) / np.linalg.norm(stock, axis=-1)
        places = np.where(same < 0.99)[0]
        ids = case["token_ids"][args.prompt]
        occurs = Counter(ids)
        norms = np.linalg.norm(stock, axis=-1)
        out[name] = {
            "rows": total,
            "rows_that_match_a_neighbour_better": shifted_better,
            "norm_ratio_median_by_prompt": [round(float(np.median(r)), 4) for r in ratios],
            "norm_ratio_range": [round(float(min(r.min() for r in ratios)), 3),
                                 round(float(max(r.max() for r in ratios)), 3)],
            "rows_under_0.99": sum(len(found) for found in low[name]),
            "prompt": {
                "whole_sequence_cosine": round(float(
                    (ours * stock).sum() / np.linalg.norm(ours) / np.linalg.norm(stock)), 5),
                "rows_under_0.99": len(places),
                "their_positions": [int(places.min()), int(places.max())] if len(places) else None,
                "by_tenth_of_the_sequence": np.histogram(
                    places, bins=10, range=(0, len(same)))[0].tolist(),
                "their_tokens": Counter(ids[int(p)] for p in places).most_common(6)
                if len(ids) == len(same) else None,
                "median_occurrences_of_their_tokens": float(np.median(
                    [occurs[ids[int(p)]] for p in places])) if len(places) and len(ids) == len(same) else None,
                "their_stock_norm_median": round(float(np.median(norms[places])), 1) if len(places) else None,
                "stock_norm_median": round(float(np.median(norms)), 1),
                "stock_norm_of_row_0": round(float(norms[0]), 1),
                "row_cosine_p1": round(float(np.quantile(same, 0.01)), 4),
                "row_cosine_least": round(float(same.min()), 4),
                "relative_error_median_p90_max": [round(float(v), 4) for v in (
                    np.median(error), np.quantile(error, 0.9), error.max())],
            },
        }
    names = list(low)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            out[f"rows_under_0.99_in_both_{first}_and_{second}"] = sum(
                len(a & b) for a, b in zip(low[first], low[second], strict=True))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
