#!/usr/bin/env python3
"""Build publication tables and figures from completed experiment outputs.

Pass --validation from run_experiment.py. Add optional measured inputs as they
become available, using a new output directory for each report snapshot.
"""
import argparse
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

MODELS = {"kakaocorp/kanana-2-3b-instruct": "Kanana-2-3B", "Qwen/Qwen3.5-2B": "Qwen3.5-2B"}
RANKS = [8, 16, 32]
METRICS = ["rouge_l", "bertscore_f1", "faithfulness", "deferral_success_rate"]
COUNTS = ["faithfulness_n", "deferral_success_n", "deferral_scored_n"]
COST_FIELDS = ["best_epoch", "last_epoch", "best_eval_loss", "trainable_params", "train_time_sec", "peak_gpu_memory_gb"]
COLORS = ["#185985", "#A94E20"]
BEHAVIORS = ["설명", "추가 질문", "판단 보류", "분류 불가"]
SHORT = ["Explain", "Clarify", "Defer", "Unclassified"]


def read_csv(path, required):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def verify_keys(frame, expected, label):
    keys = list(frame[["model", "rank"]].itertuples(index=False, name=None))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"{label}: unexpected/duplicate model–rank combinations: {keys}")


def write(frame, folder, name):
    frame.to_csv(folder / name, index=False, encoding="utf-8-sig")


def scores(frame, out, split):
    raw = frame[["model", "rank", *METRICS, *COUNTS]].copy()
    table = raw[["model", "rank"]].copy()
    table["model"] = table.model.map(MODELS)
    for column, title in zip(METRICS[:3], ("ROUGE-L F1", "BERTScore F1", "Faithfulness")):
        table[title] = raw[column].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    deferral = []
    for r in raw.itertuples():
        ok, n = int(r.deferral_success_n), int(r.deferral_scored_n)
        if not 0 <= ok <= n:
            raise ValueError(f"{split}: invalid deferral success/scored counts")
        if n and not np.isclose(r.deferral_success_rate, ok / n):
            raise ValueError(f"{split}: deferral rate disagrees with success/scored counts")
        deferral.append(f"{100 * ok / n:.1f}% ({ok}/{n})" if n else "N/A (0/0)")
    table["Deferral success"] = deferral
    table["Faithfulness valid n"] = raw.faithfulness_n.astype(int)
    write(table, out, f"{split}_scores.csv")

    base = raw.loc[raw["rank"] == 0].set_index("model")
    later = raw.loc[raw["rank"] != 0].copy()
    for metric in METRICS:
        diff = later[metric] - later.model.map(base[metric])
        if metric == "deferral_success_rate":
            later["delta_deferral_pp"] = diff * 100
        else:
            later[f"delta_{metric}"] = diff
    # These are differences of split-level reported metrics. A paired estimate
    # restricted to common valid IDs belongs in paired_faithfulness.py.
    write(later, out, f"{split}_aggregate_changes.csv")


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cost_report(validation, out):
    tuned = validation.loc[validation["rank"] > 0].copy()
    measured = tuned[COST_FIELDS].to_numpy(dtype=float)
    if not np.isfinite(measured).all() or (tuned["last_epoch"] <= 0).any():
        raise ValueError("Missing cost measurements or zero completed epochs")
    tuned["train_time_min"] = tuned.train_time_sec / 60
    tuned["mean_minutes_per_epoch"] = tuned.train_time_min / tuned.last_epoch
    write(tuned[["model", "rank", *COST_FIELDS, "train_time_min", "mean_minutes_per_epoch",
                 "faithfulness", "faithfulness_n"]].rename(columns={"peak_gpu_memory_gb": "peak_gpu_memory_gib"}),
          out, "training_cost.csv")
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    for (model, label), marker, color in zip(MODELS.items(), ("o", "D"), COLORS):
        subset = tuned[tuned.model == model].sort_values("rank")
        ax.scatter(subset.train_time_min, subset.faithfulness, marker=marker, c=color, s=55, label=label)
        for row in subset.itertuples():
            ax.annotate(f"r{row.rank}", (row.train_time_min, row.faithfulness),
                        xytext=(6, 4), textcoords="offset points", color=color)
    ax.set(xlabel="Total training time (min)", ylabel="Validation Faithfulness", ylim=(-.03, 1.05))
    ax.margins(x=.15)
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, out / "training_cost_vs_faithfulness.png")


def rank_report(path, validation, out):
    fields = ["model", "rank", "k90_median", "spectral_entropy_median"]
    spectrum = read_csv(path, fields)[fields]
    tuned = validation.loc[validation["rank"] > 0, ["model", "rank", "faithfulness", "faithfulness_n"]]
    verify_keys(spectrum, set(tuned[["model", "rank"]].itertuples(index=False, name=None)), path)
    values = spectrum.merge(tuned, on=["model", "rank"], validate="one_to_one").sort_values(["model", "rank"])
    write(values, out, "rank_spectrum_scores.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, key, label in zip(axes, ["k90_median", "spectral_entropy_median", "faithfulness"],
                              ["Directions for 90% energy (median)", "Spectral entropy (median, nat)", "Validation Faithfulness"]):
        for (model, legend), marker, color in zip(MODELS.items(), ("o", "D"), COLORS):
            group = values.loc[values.model == model]
            ax.plot(group["rank"], group[key], marker=marker, color=color, label=legend)
        ax.set(xlabel="LoRA rank", ylabel=label, xticks=RANKS)
        ax.grid(alpha=.2)
    axes[-1].set_ylim(-.03, 1.03)
    axes[0].legend(fontsize="small")
    save(fig, out / "rank_spectrum_and_faithfulness.png")


def scale_report(path, out):
    frame = read_csv(path, ["lambda", "validation_loss", "target_tokens"]).sort_values("lambda")
    if list(frame["lambda"]) != [0, .25, .5, .75, 1]:
        raise ValueError("Expected exactly five adapter scales from 0 to 1")
    if not np.isfinite(frame.validation_loss).all() or (frame.validation_loss < 0).any():
        raise ValueError("Missing or invalid token-weighted Validation loss")
    if frame.target_tokens.nunique(dropna=False) != 1 or not frame.target_tokens.gt(0).all():
        raise ValueError("Adapter scale runs must have the same positive target-token count")
    write(frame, out, "adapter_scale.csv")
    fig, ax = plt.subplots(figsize=(6, 3.7), layout="constrained")
    ax.plot(frame["lambda"], frame.validation_loss, marker="o", color=COLORS[0])
    ax.set(xlabel="Adapter strength", ylabel="Validation loss (nat / answer token)", xticks=frame["lambda"])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=.2)
    save(fig, out / "adapter_scale_loss.png")


def behavior_report(path, out):
    frame = read_csv(path, ["stage", "expected_behavior", "actual_behavior", "count", "expected_total", "row_rate"])
    keys = ["stage", "expected_behavior", "actual_behavior"]
    expected = {(s, e, a) for s in ("before", "after") for e in BEHAVIORS[:3] for a in BEHAVIORS}
    if len(frame) != len(expected) or set(frame[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Expected complete 3 × 4 matrices for both stages")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    totals = {}
    for ax, stage, title in zip(axes, ("before", "after"), ("Before tuning", "After tuning")):
        sub = frame.loc[frame.stage == stage]
        counts = sub.pivot(index="expected_behavior", columns="actual_behavior", values="count").loc[BEHAVIORS[:3], BEHAVIORS]
        if not np.isfinite(counts).all().all() or (counts < 0).any().any() or not (counts == counts.round()).all().all():
            raise ValueError("Behavior matrix requires nonnegative integer counts")
        n = counts.sum(axis=1)
        if not sub.expected_total.eq(sub.expected_behavior.map(n)).all():
            raise ValueError("Expected totals do not match behavior matrix counts")
        totals[stage] = n
        rates = counts.div(n.replace(0, np.nan), axis=0)
        im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(4), yticks=range(3), xticklabels=SHORT, yticklabels=SHORT[:3], xlabel="Actual behavior", title=title)
        ax.tick_params(axis="x", labelrotation=22)
        for i in range(3):
            for j in range(4):
                rate = rates.iloc[i,j]
                text = f"{counts.iloc[i,j]:.0f}\n{rate:.0%}" if pd.notna(rate) else "0\nN/A"
                ax.text(j, i, text, ha="center", va="center", color="white" if rate >= .55 else "#17293a")
    if not totals["before"].equals(totals["after"]):
        raise ValueError("Before and after use different expected behavior counts")
    axes[0].set_ylabel("Expected behavior")
    fig.colorbar(im, ax=axes, fraction=.04, label="Share of expected type")
    save(fig, out / "behavior_before_after.png")
    write(frame, out, "behavior_counts.csv")


def build(args, out):
    fields = ["model", "rank", *METRICS, *COUNTS]
    val = read_csv(args.validation, fields + COST_FIELDS)
    verify_keys(val, {(model, rank) for model in MODELS for rank in [0, *RANKS]}, args.validation)
    val = val.sort_values(["model", "rank"])
    scores(val, out, "validation")
    cost_report(val, out)
    if args.test:
        test = read_csv(args.test, fields).sort_values("rank")
        tuned = test.loc[test["rank"].isin(RANKS)]
        if len(tuned) != 1 or tuned.model.iloc[0] not in MODELS:
            raise ValueError("Test report requires the selected model before and after tuning")
        row = tuned.iloc[0]
        verify_keys(test, {(row.model, 0), (row.model, row['rank'])}, args.test)
        scores(test, out, "test")
    if args.spectrum:
        rank_report(args.spectrum, val, out)
    if args.scale:
        scale_report(args.scale, out)
    if args.confusion:
        behavior_report(args.confusion, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True, type=Path, help="8-row validation.csv from run_experiment.py")
    parser.add_argument("--test", type=Path, help="2-row test.csv for the selected model")
    parser.add_argument("--spectrum", type=Path, help="summary.csv from analyze_adapters.py spectrum")
    parser.add_argument("--scale", type=Path, help="scale.csv from analyze_adapters.py scale")
    parser.add_argument("--confusion", type=Path, help="confusion.csv from response_behavior.py summarize")
    parser.add_argument("--out", required=True, type=Path, help="new directory for this report snapshot")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.out.parent) as stage:
            folder = Path(stage) / "report"
            folder.mkdir()
            build(args, folder)
            os.rename(folder, args.out)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
