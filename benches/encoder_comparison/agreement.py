"""Compare three sets of saved encoder outputs prompt by prompt: stock ComfyUI, ComfyUI's
code handed BF16 activations, and the native encoder.

    python agreement.py <stock dir> <bf16 control dir> <native dir> prompts.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

stock, control, native = (Path(arg) for arg in sys.argv[1:4])
cases = json.loads(Path(sys.argv[4]).read_text())
WIDTH = {"flux": 4096, "minimax": 5120}


def rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x, y = a.astype(np.float64), b.astype(np.float64)
    return (x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1))


def whole(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


for family, sets in cases.items():
    for label, case in sets.items():
        own = case.get("t5_own_tokens", case.get("tokens"))
        pairs = {"native vs stock": (native, stock), "bf16 control vs stock": (control, stock),
                 "native vs bf16 control": (native, control)}
        out: dict[str, dict[str, object]] = {}
        for name, (first, second) in pairs.items():
            least, under, total, cosines, where, norms = 1.0, 0, 0, [], [], []
            for index in range(len(case["prompts"])):
                file = f"{family}-{label}-{index}-cond.f32"
                a = np.fromfile(first / file, "f").reshape(-1, WIDTH[family])[:own]
                b = np.fromfile(second / file, "f").reshape(-1, WIDTH[family])[:own]
                each = rows(a, b)
                cosines.append(whole(a, b))
                under += int((each < 0.99).sum())
                total += len(each)
                if each.min() < least:
                    least = float(each.min())
                    worst = int(each.argmin())
                    scale = np.linalg.norm(b.astype(np.float64), axis=-1)
                    where = [index, worst]
                    norms = [float(scale[worst]), float(np.median(scale))]
            out[name] = {"least_whole_cosine": round(min(cosines), 6), "least_row_cosine": round(least, 4),
                         "rows_under_0.99": [under, total], "worst_prompt_and_row": where,
                         "worst_row_norm_and_median_norm": [round(n, 2) for n in norms]}
        print(family, label, json.dumps(out))
