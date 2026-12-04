# Dataset split length statistics

Actual output of `scripts/compare_split_lengths.py`, run on 2026-12-04 (KST) in an isolated Linux x86_64 Python 3.13.5 virtual environment. Only Python's standard library is required; no model, GPU, training server, or additional package was used.

## Scope

This is an optional exploratory dataset analysis, not a model-performance experiment. It is archived regardless of statistical significance and is not run or required by `run_additional.py automatic` or `finish-review`. Dataset descriptive statistics remain in the main report; the detailed test is retained here for transparency. The paired Faithfulness analysis in the main experiment remains unchanged.

## Reproduce

From the repository root (use a new output path if the CSV already exists):

```bash
python -m venv .venv
.venv/bin/python scripts/compare_split_lengths.py --validation data/val.jsonl --test data/test.jsonl --out results/dataset_stats/split_lengths_reproduced.csv
```

On Windows use `.venv\Scripts\python.exe` instead.

## Input provenance

Input revision: `d1eaa20a60044b4bcb37afe44ff303f2d49f53ab`. The three original files were retrieved from this revision and their Git blob hashes were verified before execution. SHA-256:

| File | SHA-256 |
|---|---|
| `data/val.jsonl` | `d293c2c57b39cf8beb9e0840579c42442ea23a75968f0649ac3a9a69f98d65c6` |
| `data/test.jsonl` | `33e019cb891cc62ddc3de88afe7f10634fbfc7b2a4c35e8b4bece64992b0d7b2` |
| `scripts/compare_split_lengths.py` | `bb1e01671ecfb3d7f32b722d4a12dab1b394023f0df93207a760f0a3864e03fc` |

## Output

`split_lengths.csv` is the original CSV produced by the script (UTF-8 BOM, CRLF). SHA-256: `2d2f5d9c1b93d6d2b5b622355b2a200e6c05ee3ca573b68ab3591256780b6b42`.

Each split contains 100 questions and 9 disjoint source groups. The exact stratified permutation test enumerates 8,400 assignments (CB: 70; PW: 20; AG: 6). The table reports equal-weight means of within-group length medians, Test minus Validation differences, two-sided p-values, and Holm-adjusted p-values across the three length outcomes. This is an exploratory comparison conditional on within-family group exchangeability. None of the three adjusted p-values is below 0.05; this does not demonstrate equivalence of the splits.

The dataset and analysis script were not modified. No fabricated observations or model scores are included.
