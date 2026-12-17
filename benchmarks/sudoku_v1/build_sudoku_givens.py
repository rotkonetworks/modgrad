"""Givens-count sudoku split — the difficulty-GENERALIZATION exam the reference
builder doesn't make.

The reference `build_sudoku.py` filters on a `difficulty` field that is binary
0/1 in `Ritvik19/Sudoku-Dataset`, so its `test_hard` split is the SAME
distribution as train. This script splits by what actually drives deduction
depth: the number of givens (filled cells). Train on easy (many givens), test
on banded harder tiers (fewer givens) — a real difficulty ladder, self-verifying
per puzzle.

Run with the reference repo's venv so `sheaf_admm` + the HF cache are shared:

    cd /steam/rotko/sheaf-admm && JAX_PLATFORMS=cpu uv run python \
        /steam/rotko/modgrad/benchmarks/sudoku_v1/build_sudoku_givens.py \
        --output-dir datasets/sudoku_givens

Reuses `_build_split_from_puzzles` (same TRM token layout on disk) so the
training/eval pipeline consumes this dataset unchanged.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sheaf_admm.data.build_sudoku import SudokuConfig, _build_split_from_puzzles, parse_sudoku

# (split name, min givens, max givens, n puzzles, augment)
TRAIN_BAND = ("train", 30, 81, 10_000, True)
TEST_BANDS = [
    ("test_easy_in_band", 30, 81, 1_000, False),   # in-distribution control
    ("test_g25_29", 25, 29, 1_000, False),          # mildly OOD
    ("test_g21_24", 21, 24, 1_000, False),          # harder
    ("test_g17_20", 17, 20, 1_000, False),          # hardest (17 = min for uniqueness)
]
SCAN_LIMIT = 4_000_000  # rows to scan before giving up on unfilled bands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/sudoku_givens"))
    parser.add_argument("--train-size", type=int, default=TRAIN_BAND[3])
    parser.add_argument("--scan-limit", type=int, default=SCAN_LIMIT)
    args = parser.parse_args()

    from datasets import load_dataset  # shares the HF cache with the reference builder

    cfg = SudokuConfig(output_dir=args.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    bands = [(TRAIN_BAND[0], TRAIN_BAND[1], TRAIN_BAND[2], args.train_size, TRAIN_BAND[4])]
    bands += TEST_BANDS
    buckets: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {b[0]: [] for b in bands}
    histogram: Counter[int] = Counter()

    it = iter(load_dataset("Ritvik19/Sudoku-Dataset", split="train"))
    scanned = 0
    for example in it:
        if scanned >= args.scan_limit:
            break
        if all(len(buckets[b[0]]) >= b[3] for b in bands):
            break
        scanned += 1
        puzzle = example["puzzle"]
        # Blanks in this dataset are '0' (not '.'); prefer the authoritative
        # `missing` column (givens = 81 - missing) when present.
        missing = example.get("missing")
        givens = 81 - int(missing) if missing is not None else sum(
            1 for ch in puzzle if ch not in ".0"
        )
        histogram[givens] += 1
        for name, lo, hi, quota, _aug in bands:
            if lo <= givens <= hi and len(buckets[name]) < quota:
                buckets[name].append(
                    (parse_sudoku(puzzle), parse_sudoku(example["solution"]))
                )
                break  # each puzzle lands in exactly one split — no leakage

    print(f"scanned {scanned} rows; givens distribution (top 20):")
    for g, n in sorted(histogram.items())[:20]:
        print(f"  {g:>2} givens: {n}")
    for name, _lo, _hi, quota, _aug in bands:
        got = len(buckets[name])
        flag = "" if got >= quota else f"  ⚠ UNDER QUOTA ({quota})"
        print(f"  split {name}: {got}{flag}")

    for name, _lo, _hi, _quota, aug in bands:
        if buckets[name]:
            _build_split_from_puzzles(name, iter(buckets[name]), cfg, aug)

    meta = {
        "bands": [
            {"split": b[0], "givens_min": b[1], "givens_max": b[2], "count": len(buckets[b[0]])}
            for b in bands
        ],
        "scanned": scanned,
        "source": "Ritvik19/Sudoku-Dataset",
        "histogram": {str(k): v for k, v in sorted(histogram.items())},
    }
    (cfg.output_dir / "givens_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. Dataset saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
