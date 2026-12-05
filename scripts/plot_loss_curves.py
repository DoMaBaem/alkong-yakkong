#!/usr/bin/env python3
"""Generate report-style Train and Validation loss curves for seed 42.

Run from the alkong-yakkong repository root with Python 3.10+ and Matplotlib
3.6+. The six run folders in results/final-seed42/train contain the inputs.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, LogLocator, MultipleLocator


MODEL_FAMILIES = {
    "kanana-2-3b-instruct": ("Kanana", "#365D8D"),
    "Qwen3.5-2B": ("Qwen", "#C7853C"),
}


RANK_STYLES = {
    8: {"marker": "o", "linestyle": (0, (5, 3))},
    16: {"marker": "s", "linestyle": (0, (5, 2, 1.2, 2))},
    32: {"marker": "D", "linestyle": "-"},
}


REPORT_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
    "axes.titlesize": 11, "axes.titleweight": "medium", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.linewidth": .8,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 10,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 300, "axes.axisbelow": True,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def epoch_losses(history):
    """Average logged train-loss windows by the number of optimizer steps."""
    train = sorted((row for row in history if "loss" in row), key=lambda row: row["step"])
    validation = sorted((row for row in history if "eval_loss" in row), key=lambda row: row["step"])
    if not train or not validation:
        raise ValueError("The log must include both loss and eval_loss records.")

    epochs, train_losses, val_losses = [], [], []
    previous_step = index = 0
    for evaluation in validation:
        end_step = evaluation["step"]
        window_end = previous_step
        weighted_loss = 0
        while index < len(train) and train[index]["step"] <= end_step:
            entry = train[index]
            steps = entry["step"] - window_end
            if steps <= 0 or not math.isfinite(entry["loss"]):
                raise ValueError("Invalid train-loss logging window.")
            weighted_loss += steps * entry["loss"]
            window_end = entry["step"]
            index += 1
        if window_end != end_step or end_step <= previous_step or not math.isfinite(evaluation["eval_loss"]):
            raise ValueError(f"Incomplete or invalid loss records for epoch {evaluation['epoch']}.")
        epochs.append(evaluation["epoch"])
        train_losses.append(weighted_loss / (end_step - previous_step))
        val_losses.append(evaluation["eval_loss"])
        previous_step = end_step
    return epochs, train_losses, val_losses


def load_comparison(runs_dir):
    curves = {}
    dataset_sizes = set()
    for slug, (model_name, _) in MODEL_FAMILIES.items():
        curves[model_name] = []
        for rank in RANK_STYLES:
            run_dir = runs_dir / f"{slug}-r{rank}"
            config = read_json(run_dir / "train_config.json")
            epochs, train_loss, val_loss = epoch_losses(read_json(run_dir / "log_history.json"))
            if [(row["epoch"], row["eval_loss"]) for row in config["eval_loss_by_epoch"]] != list(zip(epochs, val_loss)):
                raise ValueError(f"Validation logs do not match the training configuration for {run_dir.name}.")
            if config["last_epoch"] != epochs[-1] or config["hyperparameters"]["lora_rank"] != rank:
                raise ValueError(f"Unexpected final epoch or LoRA rank for {run_dir.name}.")
            if config["best_epoch"] not in epochs or val_loss[epochs.index(config["best_epoch"])] != min(val_loss):
                raise ValueError(f"Best checkpoint does not match the validation minimum for {run_dir.name}.")
            dataset_sizes.add((config["data"]["train_n"], config["data"]["val_n"]))
            curves[model_name].append({
                "rank": rank,
                "epochs": epochs,
                "train": train_loss,
                "validation": val_loss,
                "best_epoch": config["best_epoch"],
            })
    if len(dataset_sizes) != 1:
        raise ValueError("The comparison requires the same dataset sizes in all six runs.")
    return curves


def report_grid(ax, axis="y"):
    ax.grid(axis=axis, color="#d9dde3", linewidth=.6, alpha=.8)
    ax.tick_params(length=3, width=.7)


def plot_comparison(curves, metric, output):
    is_train = metric == "train"
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.55))
    epochs = sorted({epoch for group in curves.values() for curve in group for epoch in curve["epochs"]})
    for letter, ax, (model_name, color) in zip("ab", axes, MODEL_FAMILIES.values(), strict=True):
        group = curves[model_name]
        for curve in group:
            ax.plot(curve["epochs"], curve[metric], color=color, linewidth=1.5, markersize=4.4,
                    markerfacecolor="white", markeredgewidth=1.15, **RANK_STYLES[curve["rank"]])
            if not is_train:
                best = curve["best_epoch"]
                best_loss = curve[metric][curve["epochs"].index(best)]
                ax.scatter(best, best_loss, facecolors="none", edgecolors=color,
                           linewidths=.85, s=64, zorder=4)

        ax.set_title(f"({letter})  {model_name}", loc="left", pad=8)
        ax.set_xticks(epochs, [f"{epoch:g}" for epoch in epochs])
        ax.set(xlim=(epochs[0] - .22, epochs[-1] + .22), xlabel="Epoch")
        if is_train:
            ax.set(yscale="log", ylim=(.0045, 1.13), ylabel="Train loss (log scale)")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.tick_params(axis="y", which="minor", length=0)
        else:
            losses = [loss for curve in group for loss in curve[metric]]
            ax.set(ylim=(min(losses) - .011, max(losses) + .012), ylabel="Validation loss (nat/token)")
            ax.yaxis.set_major_locator(MultipleLocator(.025))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        report_grid(ax, "both")

    rank_handles = [
        Line2D([0], [0], color="#444444", linewidth=1.5, markersize=4.4,
               markerfacecolor="white", label=f"r{rank}", **style)
        for rank, style in RANK_STYLES.items()
    ]
    fig.legend(handles=rank_handles, ncol=3, loc="upper center", bbox_to_anchor=(.52, .992),
               columnspacing=1.7, handlelength=2.8)
    fig.subplots_adjust(left=.10, right=.975, top=.79, bottom=.18, wspace=.34)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/final-seed42/train"),
                        help="Directory containing the six training run folders.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/report/figures"),
                        help="Directory where the two PNG figures are saved.")
    args = parser.parse_args()

    curves = load_comparison(args.runs_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(REPORT_STYLE):
        for metric in ("train", "validation"):
            output = args.output_dir / f"{metric}_loss_all_runs.png"
            plot_comparison(curves, metric, output)
            print(output)


if __name__ == "__main__":
    main()
