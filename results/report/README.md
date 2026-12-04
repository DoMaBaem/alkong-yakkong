# DUR QA report figures

Five measured experimental-result figures used in the project report. All images are generated with Matplotlib at 300 DPI. No model training or GPU is needed to regenerate these charts.

From the repository root:

```bash
python -m pip install -r results/report/requirements.txt
python scripts/plot_report_figures.py
```

Optional flags: `--data`, `--baseline-csv`, and `--out`.

## Data provenance

- Figure 1 reads the existing `results/baseline-server-seed42/validation/by_category.csv` (PR #10) directly. The CSV is a category-level evaluation output, not a training dataset; it is not duplicated here.
- Figures 1-a, 2, 2-a and 3 use `results/report/results.json`: rounded measured summary values reported in the final report (seed 42). The underlying per-question scores and complete epoch logs have not been independently recovered here.
- Pairwise comparisons use each model pair's own common valid question set; differences are descriptive, not significance tests. The common-valid plot has an expanded x-axis.
- Training duration includes evaluation and checkpoint saving, and epoch counts differ due to early stopping. Peak GPU memory is allocated memory.
- Figure 3 includes only observed best epoch/loss points, with separate model y-axis scales; it does not imply a full learning curve.

## Figures

| File | Description |
|---|---|
| `fig01_validation_baseline.png` | Category-level baseline metrics |
| `fig01a_common_valid.png` | Paired common-valid Faithfulness |
| `fig02_time_faithfulness.png` | Total training time vs. validation Faithfulness |
| `fig02a_training_efficiency.png` | Epoch duration and peak allocated GPU memory |
| `fig03_best_checkpoints.png` | Best epoch and minimum validation loss |

