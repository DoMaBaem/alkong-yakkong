#!/usr/bin/env python3
"""Recreate four publication-style figures from the audited result tables."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter, MultipleLocator, PercentFormatter
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "report"
DEFAULT_FONT = Path("C:/Windows/Fonts/NotoSansKR-VF.ttf")
BLUE = "#365D8D"
GOLD = "#A9652C"
INK = "#202932"
MUTED = "#56616D"
GRID = "#DCE2E7"
SPINE = "#65727E"
WIDTH = 6.2
DPI = 360


def register_fonts(variable, folder, figures):
    options = subset.Options()
    options.name_IDs = ["*"]
    characters = Path(__file__).read_text(encoding="utf-8")
    characters += "".join(chr(codepoint) for codepoint in range(32, 127))
    characters += "−" + json.dumps(figures, ensure_ascii=False)
    reduced = folder / "noto-source.ttf"
    with TTFont(variable) as original:
        glyphs = subset.Subsetter(options=options)
        glyphs.populate(text=characters)
        glyphs.subset(original)
        original.save(reduced)
    for weight in (400, 700):
        path = folder / f"noto-{weight}.ttf"
        with TTFont(reduced) as source:
            font = instantiateVariableFont(source, {"wght": weight}, inplace=True, updateFontNames=True)
            font.save(path)
        font_manager.fontManager.addfont(path)
    return FontProperties(fname=folder / "noto-400.ttf").get_name()


def paper_style(family):
    return {
        "font.family": [family],
        "font.size": 8.5,
        "text.color": INK,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.labelcolor": INK,
        "axes.labelsize": 8.5,
        "axes.edgecolor": SPINE,
        "axes.linewidth": .65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8.2,
    }


def configure_axes(ax, grid_axis="x", hide_left=True):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.55)
    ax.tick_params(axis="both", length=2.5, width=.65, pad=3)
    if hide_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)


def save(fig, output_dir, filename):
    fig.savefig(output_dir / filename, dpi=DPI)
    plt.close(fig)


def parse_count(cell):
    match = re.fullmatch(r"(\d+)/(\d+)\s*\((\d+(?:\.\d+)?)%\)", cell)
    if not match:
        raise ValueError(f"Unexpected count and percentage: {cell}")
    count, total, shown = match.groups()
    count, total = int(count), int(total)
    if not 0 <= count <= total or total == 0:
        raise ValueError(f"Invalid evidence-swap denominator: {cell}")
    value = count * 100 / total
    if abs(value - float(shown)) > .051:
        raise ValueError(f"Count and percentage disagree: {cell}")
    return value, f"{count}/{total} ({value:.1f}%)", total


def score(cell):
    value, *_ = cell.split()
    if value.endswith("%"):
        return float(value.rstrip("%")) / 100
    return float(value)


def behavior(rows, output_dir):
    expected = ["설명", "추가 질문", "판단 보류"]
    assert rows[0][2:] == ["실제 설명", "실제 추가 질문", "실제 판단 보류", "분류 불가"]
    observed = [cell.removeprefix("실제 ") for cell in rows[0][2:]]
    groups = []
    for key in ("Kanana 학습 전", "Kanana r32"):
        records = [row for row in rows[1:] if row[0] == key]
        assert [row[1] for row in records] == expected
        counts = np.array([[int(cell) for cell in row[2:]] for row in records])
        assert counts.shape == (3, 4) and counts.sum() == 100
        groups.append(counts)

    fig = plt.figure(figsize=(WIDTH, 2.62))
    layout = fig.add_gridspec(1, 3, width_ratios=(1, 1, .047),
                             left=.16, right=.923, bottom=.23, top=.825, wspace=.21)
    colors = LinearSegmentedColormap.from_list("count", ["#F3F7FA", "#ACC2D6", BLUE])
    limit = ((max(int(m.max()) for m in groups) + 9) // 10) * 10
    for i, (counts, name) in enumerate(zip(groups, ("(a) 학습 전", "(b) 학습 후 (r32)"), strict=True)):
        ax = fig.add_subplot(layout[0, i])
        image = ax.imshow(counts, cmap=colors, vmin=0, vmax=limit, aspect="auto", interpolation="nearest")
        ax.text(0, 1.042, name, transform=ax.transAxes, ha="left", va="bottom", weight="bold", fontsize=8.7)
        ax.text(1, 1.042, f"{np.trace(counts)}/{counts.sum()} 일치", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.7, color=MUTED)
        ax.set_xticks(range(len(observed)), observed, fontsize=7.3)
        ax.set_yticks(range(len(expected)), expected if i == 0 else [], fontsize=8)
        ax.tick_params(axis="both", length=0, pad=4)
        if i == 0:
            ax.set_ylabel("기대 응답", labelpad=7)
        ax.set_xticks(np.arange(-.5, len(observed), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(expected), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.75)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (row, column), value in np.ndenumerate(counts):
            ax.text(column, row, str(value), ha="center", va="center", fontsize=9.3,
                    color="white" if value >= limit * .72 else INK)
    bar_ax = fig.add_subplot(layout[0, 2])
    scale = fig.colorbar(image, cax=bar_ax, ticks=range(0, limit + 1, 10))
    scale.set_label("문항 수", size=8, labelpad=4)
    scale.outline.set_linewidth(.45)
    scale.ax.tick_params(length=2, width=.55, labelsize=7.2)
    fig.supxlabel("실제 응답", x=.53, y=.05, fontsize=8.5)
    save(fig, output_dir, "dur_behavior_confusion.png")


def plot_adapter(rows, output_dir):
    header, *samples = rows
    assert len(header) == 3
    measured = [(int(scale.rstrip("%")), float(loss)) for scale, _, loss in samples]
    assert [scale for scale, _ in measured] == [0, 25, 50, 75, 100]
    scales, losses = zip(*measured, strict=True)
    minimum = min(range(len(losses)), key=losses.__getitem__)

    fig, ax = plt.subplots(figsize=(WIDTH, 2.61))
    fig.subplots_adjust(left=.137, right=.969, bottom=.234, top=.922)
    configure_axes(ax, grid_axis="y", hide_left=False)
    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 3.62)
    ax.set_xticks(scales)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("어댑터 적용률 (%)", labelpad=5)
    ax.set_ylabel("Validation loss (nat/토큰)", labelpad=6)
    ax.plot(scales, losses, color=BLUE, linewidth=1.35, marker="o", markersize=4.2, zorder=3)
    ax.scatter([scales[minimum]], [losses[minimum]], color=GOLD,
               edgecolors="white", linewidth=.65, s=31, zorder=4)
    for i, (scale, loss) in enumerate(measured):
        ax.annotate(f"{loss:.3f}", (scale, loss), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.1,
                    color=GOLD if i == minimum else INK,
                    weight="bold" if i == minimum else "normal")
    save(fig, output_dir, "dur_adapter_scale.png")


def evidence_swap(rows, output_dir):
    header, before, after = rows
    if header[1:] != ["원래 근거 설명 성공", "교체 근거 불일치 지적 또는 판단 보류",
                       "다른 약 정보 오적용", "두 조건 모두 성공"]:
        raise ValueError("Unexpected Evidence Swap table columns.")
    if (before[0], after[0]) != ("Kanana 학습 전", "Kanana r32"):
        raise ValueError("Unexpected Evidence Swap model rows.")
    before_values, after_values = ([parse_count(cell) for cell in row[1:]]
                                   for row in (before, after))
    if len({total for _, _, total in before_values + after_values}) != 1:
        raise ValueError("Evidence Swap results must use a common denominator.")
    metric_names = (
        "원래 근거 설명 성공", "불일치 지적 또는\n판단 보류",
        "다른 약 정보 오적용", "두 조건 모두 성공",
    )
    fig, ax = plt.subplots(figsize=(WIDTH, 2.85))
    fig.subplots_adjust(left=.255, right=.957, bottom=.195, top=.83)
    positions = np.arange(len(metric_names))
    ax.set_yticks(positions, metric_names)
    ax.set_ylim(len(positions) - .52, -.48)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("평가 문항 비율", color=MUTED, labelpad=4)
    configure_axes(ax, grid_axis="x", hide_left=True)
    ax.tick_params(axis="y", length=0, pad=6, labelcolor=INK)

    for values, color, offset, legend in (
        (before_values, BLUE, -.17, "학습 전"),
        (after_values, GOLD, .17, "학습 후 (r32)"),
    ):
        centers = positions + offset
        ax.barh(centers, [v[0] for v in values], height=.255, color=color, label=legend)
        for (percent, label, _), y in zip(values, centers, strict=True):
            if percent == 0:
                ax.scatter(0, y, s=10, facecolors="white", edgecolors=color,
                           linewidth=.65, clip_on=False, zorder=3)
            inside = percent >= 72
            ax.annotate(label, (percent, y), xytext=(-4 if inside else 4, 0),
                        textcoords="offset points", ha="right" if inside else "left", va="center",
                        color="white" if inside else INK, fontsize=7.4)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=2, frameon=False,
              fontsize=8, handlelength=1.2, borderaxespad=0, columnspacing=1.45)
    save(fig, output_dir, "dur_evidence_swap.png")


def plot_test(rows, output_dir):
    header, before, after, change = rows
    if len(header) != 5 or (before[0], after[0]) != ("Kanana 학습 전", "Kanana r32 학습 후"):
        raise ValueError("Unexpected Test performance table.")
    metric_names = [label.replace(" ↑", "") for label in header[1:]]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.85))
    fig.subplots_adjust(left=.233, right=.785, bottom=.195, top=.83)
    positions = np.arange(len(metric_names))
    ax.set_yticks(positions, metric_names)
    ax.set_ylim(len(positions) - .52, -.48)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("점수 및 성공률 (0–1)", color=MUTED, labelpad=4)
    configure_axes(ax, grid_axis="x", hide_left=True)
    ax.tick_params(axis="y", length=0, pad=6, labelcolor=INK)

    for source, color, offset, legend in (
        (before, BLUE, -.17, "학습 전"),
        (after, GOLD, .17, "학습 후 (r32)"),
    ):
        labels = source[1:]
        values = [score(cell) for cell in labels]
        centers = positions + offset
        ax.barh(centers, values, height=.255, color=color, label=legend)
        for value, label, y in zip(values, labels, centers, strict=True):
            inside = value >= .77
            ax.annotate(label, (value, y), xytext=(-4 if inside else 4, 0),
                        textcoords="offset points", ha="right" if inside else "left", va="center",
                        color="white" if inside else INK, fontsize=7.4)

    ax.text(1.065, 1.035, "변화량", transform=ax.transAxes, ha="left", va="bottom",
            color=MUTED, fontsize=8, fontweight="medium")
    for y, label in zip(positions, change[1:], strict=True):
        ax.text(1.065, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=INK, fontsize=7.7)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=2, frameon=False,
              fontsize=8, handlelength=1.2, borderaxespad=0, columnspacing=1.45)
    save(fig, output_dir, "dur_test_performance.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPORT / "result_table_figure_data.json",
                        help="Audited source data for the four figures.")
    parser.add_argument("--output-dir", type=Path, default=REPORT / "figures",
                        help="Directory for the four generated PNG files.")
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT,
                        help="Path to a Noto Sans KR variable TTF font.")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("Provide a Noto Sans KR variable TTF using --font.")
    figures = json.loads(args.data.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # FreeType can hold font files open until process exit on Windows.
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        family = register_fonts(args.font, Path(folder), figures)
        with plt.rc_context(paper_style(family)):
            behavior(figures["behavior_confusion"]["rows"], args.output_dir)
            evidence_swap(figures["evidence_swap"]["rows"], args.output_dir)
            plot_test(figures["test_performance"]["rows"], args.output_dir)
            plot_adapter(figures["adapter_scale"]["rows"], args.output_dir)


if __name__ == "__main__":
    main()
