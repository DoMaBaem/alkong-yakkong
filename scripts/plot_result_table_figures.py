#!/usr/bin/env python3
"""Recreate four Korean figures from the final report's audited result tables."""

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
GOLD = "#C7853C"
INK = "#23313F"
SECONDARY = "#526579"
LINE = "#D9DDE3"
TEST_INK = "#26374C"
MUTED = "#536578"
GRID = "#DDE4EC"


def static_fonts(variable, folder, figures):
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
    static = {}
    for weight in (400, 600, 700):
        path = folder / f"noto-{weight}.ttf"
        with TTFont(reduced) as source:
            instance = instantiateVariableFont(source, {"wght": weight}, inplace=True,
                                               updateFontNames=weight in (400, 700))
            instance.save(path)
        static[weight] = path
    return static


def diagnostic_style(fonts):
    for weight in (400, 700):
        font_manager.fontManager.addfont(fonts[weight])
    family = [FontProperties(fname=fonts[400]).get_name()]
    plt.rcParams.update({
        "font.family": family,
        "font.size": 10,
        "text.color": INK,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.labelcolor": SECONDARY,
        "axes.edgecolor": "#424E5B",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
    })


def section_title(fig, title, subtitle):
    fig.text(.065, .944, title, ha="left", va="top", fontsize=19, weight="bold")
    fig.text(.065, .848, subtitle, ha="left", va="top", fontsize=10.5, color=SECONDARY)


def save(fig, output_dir, filename):
    fig.savefig(output_dir / filename, dpi=300)
    plt.close(fig)


def behavior(rows, output_dir):
    expected = ["설명", "추가 질문", "판단 보류"]
    assert rows[0][2:] == ["실제 설명", "실제 추가 질문", "실제 판단 보류", "분류 불가"]
    observed = [cell.removeprefix("실제 ") for cell in rows[0][2:]]
    comparisons = (("Kanana 학습 전", BLUE), ("Kanana r32", GOLD))
    groups = []
    for model, color in comparisons:
        selected = [row for row in rows[1:] if row[0] == model]
        assert [row[1] for row in selected] == expected
        counts = np.array([[int(cell) for cell in row[2:]] for row in selected])
        assert counts.shape == (3, 4) and counts.sum() == 100
        groups.append((model, color, counts))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.35))
    fig.subplots_adjust(left=.145, right=.877, bottom=.228, top=.683, wspace=.145)
    section_title(fig, "학습 전후 응답 유형 혼동행렬", "동일 Test 100문항 · 행은 기대 응답, 열은 실제 응답")
    cmap = LinearSegmentedColormap.from_list("common_scale", ["#F3F6FA", "#9CB7D5", BLUE])
    limit = ((max(int(group[2].max()) for group in groups) + 9) // 10) * 10

    for index, (ax, (model, color, counts)) in enumerate(zip(axes, groups, strict=True)):
        image = ax.imshow(counts, aspect="auto", cmap=cmap, vmin=0, vmax=limit, interpolation="nearest")
        ax.set_title(model, color=color, loc="left", fontsize=12.5, weight="bold", pad=12)
        ax.text(1, 1.065, f"기대 응답 일치 {np.trace(counts)}/{counts.sum()}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=SECONDARY)
        ax.set_xticks(range(len(observed)), observed, fontsize=9.6)
        ax.set_yticks(range(len(expected)), expected if index == 0 else [""] * len(expected), fontsize=10)
        ax.tick_params(axis="both", length=0, pad=8)
        ax.set_xticks(np.arange(-.5, len(observed), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(expected), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (row, col), count in np.ndenumerate(counts):
            ax.text(col, row, str(count), ha="center", va="center", fontsize=15,
                    color="white" if count >= limit * .55 else INK, weight="bold")

    bar_ax = fig.add_axes([.902, .257, .014, .40])
    scale = fig.colorbar(image, cax=bar_ax, ticks=range(0, limit + 1, 10))
    bar_ax.text(0, 1.115, "문항 수", transform=bar_ax.transAxes, ha="left", va="bottom",
                fontsize=9, color=SECONDARY)
    scale.outline.set_visible(False)
    scale.ax.tick_params(length=2.5, width=.6, labelsize=8.5)
    fig.text(.065, .058, "일치 건수는 대각선 세 칸의 합이며 분류 불가 문항도 분모에 포함했습니다.",
             fontsize=9.3, color=SECONDARY)
    save(fig, output_dir, "dur_behavior_confusion.png")


def parse_count(cell):
    match = re.fullmatch(r"(\d+)/(\d+)\s*\((\d+(?:\.\d+)?)%\)", cell)
    if not match:
        raise ValueError(f"Unexpected count and percentage: {cell}")
    count, total, shown = match.groups()
    count, total = int(count), int(total)
    value = count * 100 / total
    if not 0 <= count <= total or abs(value - float(shown)) > .051:
        raise ValueError(f"Count and percentage disagree: {cell}")
    return value, f"{count}/{total} ({value:.1f}%)", total


def evidence_swap(rows, output_dir):
    assert rows[0][1:] == ["원래 근거 설명 성공", "교체 근거 불일치 지적 또는 판단 보류",
                            "다른 약 정보 오적용", "두 조건 모두 성공"]
    assert [row[0] for row in rows[1:]] == ["Kanana 학습 전", "Kanana r32"]
    labels = ["원래 근거 설명 성공", "교체 근거 불일치 지적\n또는 판단 보류",
              "다른 약 근거 오적용\n(높을수록 오류가 많음)", "두 조건 모두 성공"]
    model_data = [[parse_count(cell) for cell in row[1:]] for row in rows[1:]]
    totals = {item[2] for group in model_data for item in group}
    if len(totals) != 1:
        raise ValueError("Evidence-swap results must use a common denominator.")
    total = totals.pop()

    fig, ax = plt.subplots(figsize=(10.5, 4.75))
    fig.subplots_adjust(left=.285, right=.935, bottom=.19, top=.715)
    section_title(fig, "근거 교체에 따른 응답 변화", f"동일 Validation 질문 {total}쌍 · 지표별 관측 비율")

    y = np.arange(len(labels))
    for i, (model, color, group) in enumerate(zip((row[0] for row in rows[1:]), (BLUE, GOLD),
                                                 model_data, strict=True)):
        ticks = y + (i - .5) * .34
        ax.barh(ticks, [value for value, _, _ in group], height=.27, color=color, label=model, zorder=3)
        for yi, (value, annotation, _) in zip(ticks, group, strict=True):
            if value == 0:
                ax.plot([0], [yi], marker="o", linestyle="none", markerfacecolor="white",
                        markeredgecolor=color, markersize=4.3, zorder=4, clip_on=False)
            ax.text(value + 1.8, yi, annotation, ha="left", va="center",
                    fontsize=9.3, color=INK, clip_on=False)

    ax.set_yticks(y, labels, fontsize=10.5)
    ax.get_yticklabels()[2].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="x", color=LINE, linewidth=.75, zorder=0)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", length=3, width=.65, labelsize=9.5)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.028), borderaxespad=0,
              ncol=2, fontsize=10, handlelength=1.45, columnspacing=1.7)
    fig.text(.065, .054, "오적용은 교체 근거의 사유나 적용 조건을 질문 속 약에 적용한 경우입니다.",
             fontsize=9.3, color=SECONDARY)
    save(fig, output_dir, "dur_evidence_swap.png")


def configure_axes(ax, *, grid_axis, font):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9AAABA")
        ax.spines[side].set_linewidth(.7)
    ax.tick_params(colors=MUTED, width=.65, length=3)
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontproperties(font(10))


def score(cell):
    value, *_ = cell.split()
    if value.endswith("%"):
        return float(value.rstrip("%")) / 100
    return float(value)


def plot_test(rows, output_dir, font):
    header, baseline, tuned, change = rows
    assert baseline[0] == "Kanana 학습 전"
    assert tuned[0] == "Kanana r32 학습 후"
    assert len(header) == 5
    names = [name.replace(" ↑", "") for name in header[1:]]
    fig, ax = plt.subplots(figsize=(10.5, 4.45), facecolor="white")
    fig.subplots_adjust(left=.196, right=.818, bottom=.161, top=.772)
    fig.text(.196, .933, "Kanana 학습 전후 Test 성능", color=TEST_INK, fontproperties=font(18, bold=True))
    fig.text(.196, .865, "동일 Test 100문항", color=MUTED, fontproperties=font(10.3))

    positions = list(range(len(names)))
    ax.set_xlim(0, 1)
    ax.set_ylim(len(names) - .42, -.58)
    ax.set_yticks(positions, names)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    configure_axes(ax, grid_axis="x", font=font)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_xlabel("점수 및 성공률 (0–1)", color=MUTED, fontproperties=font(10), labelpad=7)

    for stage, color, offset, legend in (
        (baseline[1:], BLUE, -.17, "학습 전"),
        (tuned[1:], GOLD, .17, "학습 후 (r32)"),
    ):
        centers = [p + offset for p in positions]
        numbers = [score(cell) for cell in stage]
        ax.barh(centers, numbers, color=color, height=.265, label=legend)
        for x, y, cell in zip(numbers, centers, stage, strict=True):
            inside = x > .83
            ax.annotate(
                cell, (x, y), xytext=(-6 if inside else 6, 0), textcoords="offset points",
                ha="right" if inside else "left", va="center",
                color="#132234" if inside else TEST_INK, fontproperties=font(9.2, bold=True),
                annotation_clip=False,
            )

    for p, cell in zip(positions, change[1:], strict=True):
        ax.text(1.045, p, cell, transform=ax.get_yaxis_transform(), color=TEST_INK,
                va="center", fontproperties=font(9.4, bold=True))
    ax.text(1.045, 1.037, "변화량", transform=ax.transAxes, color=MUTED,
            ha="left", va="bottom", fontproperties=font(10, bold=True))
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.012), ncol=2, frameon=False,
              prop=font(9.4), handlelength=1.2, borderaxespad=0, columnspacing=1.4)
    fig.text(.196, .035, "변화량은 반올림 전 값으로 계산. 마지막 행의 변화량 단위는 %p.",
             color=MUTED, fontproperties=font(8.7))
    fig.savefig(output_dir / "dur_test_performance.png", dpi=280, facecolor="white")
    plt.close(fig)


def plot_adapter(rows, output_dir, font):
    header, *samples = rows
    assert len(header) == 3
    measured = [(int(scale.rstrip("%")), float(loss)) for scale, _, loss in samples]
    assert [scale for scale, _ in measured] == [0, 25, 50, 75, 100]
    scales, losses = zip(*measured, strict=True)
    min_index = min(range(len(losses)), key=losses.__getitem__)
    fig, ax = plt.subplots(figsize=(10.5, 4.08), facecolor="white")
    fig.subplots_adjust(left=.116, right=.961, bottom=.169, top=.776)
    fig.text(.116, .932, "어댑터 적용률과 Validation loss", color=TEST_INK,
             fontproperties=font(18, bold=True))
    fig.text(.116, .858, "고정 Kanana r32 체크포인트에서 측정한 5개 조건", color=MUTED,
             fontproperties=font(10.3))

    ax.set_xlim(-4, 104)
    ax.set_ylim(0, 3.72)
    ax.set_xticks(scales, [f"{scale}%" for scale in scales])
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    configure_axes(ax, grid_axis="y", font=font)
    ax.set_xlabel("어댑터 적용률", color=MUTED, fontproperties=font(10), labelpad=7)
    ax.set_ylabel("Validation loss (nat/토큰)", color=MUTED, fontproperties=font(10), labelpad=8)
    ax.plot(scales, losses, color=BLUE, linewidth=1.8, marker="o", markersize=5.1, zorder=3)
    min_scale, min_loss = measured[min_index]
    ax.scatter([min_scale], [min_loss], color=GOLD, edgecolors="white", linewidths=1, s=79, zorder=4)
    for i, (scale, loss) in enumerate(measured):
        is_min = i == min_index
        ax.annotate(
            f"{loss:.3f}" + (" 최저" if is_min else ""), (scale, loss),
            xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
            color="#7F4B17" if is_min else TEST_INK, fontproperties=font(10, bold=is_min),
        )
    fig.savefig(output_dir / "dur_adapter_scale.png", dpi=280, facecolor="white")
    plt.close(fig)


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
    with TemporaryDirectory(ignore_cleanup_errors=True) as cache:
        fonts = static_fonts(args.font, Path(cache), figures)
        with plt.rc_context():
            diagnostic_style(fonts)
            behavior(figures["behavior_confusion"]["rows"], args.output_dir)
            evidence_swap(figures["evidence_swap"]["rows"], args.output_dir)

        def font(size, *, bold=False):
            return FontProperties(fname=fonts[600 if bold else 400], size=size)

        plot_test(figures["test_performance"]["rows"], args.output_dir, font)
        plot_adapter(figures["adapter_scale"]["rows"], args.output_dir, font)


if __name__ == "__main__":
    main()
