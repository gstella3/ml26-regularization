"""Generate the 1x4 leave-one-out (LOO) forest plot for the poster.

Reads group == "loo" rows from comparisons.csv for the four poster datasets
(mfeat-factors, cnae-9, adult, bank-marketing), plots diff = (CT - X) - CT
with 95% confidence intervals, and saves PNG (200 dpi, 2054x640 px) and PDF
to <out> (default: results/real/analysis/figures/loo_forest).
"""
import argparse
import math
import sys
import warnings
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

import regabl  # noqa: F401
from regabl import figures
from regabl.data import DATASETS

FIGSIZE = (10.27, 3.2)  # inches -> 2054 x 640 px at 200 dpi
DPI = 200
MIN_FONT_PT = 10
LOO_ORDER = ("L2", "DO", "BN", "SE", "SWA", "MU")

CYAN = "#1b8fb0"
POINT_GRAY = "#6b7280"
BAR_GRAY = "#9ca3af"
TEXT_GRAY = "#4b5563"
LABEL_DARK = "#1f2937"
HIGHLIGHT = "#e07b39"


def _nice_tick(max_abs):
    """Choose a clean symmetric tick value X for (-X, 0, +X) given max(|lo|, |hi|)."""
    if max_abs <= 0 or math.isnan(max_abs):
        return 1.0
    candidates = (0.1, 0.2, 0.25, 0.4, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0)
    # Pick the largest candidate <= 1.05 * max_abs so the ticks sit near the data extent.
    valid = [c for c in candidates if c <= 1.05 * max_abs]
    return valid[-1] if valid else candidates[0]


def _format_tick(val):
    if val == 0:
        return "0"
    sign = "+" if val > 0 else "-"
    mag = abs(val)
    text = f"{mag:.0f}" if mag == int(mag) else f"{mag:g}"
    return f"{sign}{text}"


def _format_diff(val):
    text = f"{val:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def _check_font_sizes(fig):
    """Warn if any visible text artist in `fig` is smaller than MIN_FONT_PT."""
    for text in fig.findobj(match=lambda o: hasattr(o, "get_fontsize") and hasattr(o, "get_text")):
        if text.get_text() and text.get_visible() and text.get_fontsize() < MIN_FONT_PT:
            warnings.warn(
                f"text {text.get_text()!r} has fontsize {text.get_fontsize()} < {MIN_FONT_PT} pt"
            )


def plot_loo_forest(comparisons, out_path, datasets=DATASETS):
    """Build the 1x4 LOO forest plot and save PNG + PDF."""
    if len(datasets) != 4:
        raise ValueError(f"expected 4 datasets for 1x4 grid, got {len(datasets)}")

    loo = comparisons[comparisons["group"] == "loo"]
    y_positions = list(range(len(LOO_ORDER)))
    row_labels = [f"CT-{r}" for r in LOO_ORDER]

    fig = Figure(figsize=FIGSIZE, dpi=DPI, facecolor="white", layout="constrained")
    axes = fig.subplots(1, 4, sharex=True, sharey=True)

    # First pass: collect rows and compute global symmetric x-limits across all 4 datasets.
    per_dataset = []
    global_bounds = []
    for dataset in datasets:
        sub = loo[loo["dataset"] == dataset]
        rows_data = []
        for y, reg in zip(y_positions, LOO_ORDER):
            found = sub[sub["label"] == reg]
            if found.empty or math.isnan(found.iloc[0]["diff"]):
                warnings.warn(f"missing loo row for {dataset}/CT-{reg}")
                continue
            r = found.iloc[0]
            diff, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
            rows_data.append((y, diff, lo, hi))
            for v in (diff, lo, hi):
                if not math.isnan(v):
                    global_bounds.append(abs(v))
        per_dataset.append(rows_data)

    max_abs = max(global_bounds) if global_bounds else 1.0
    tick_val = _nice_tick(max_abs)
    xlim = max(max_abs * 1.18, tick_val * 1.15)
    dx = 0.04 * (2.0 * xlim)

    for col, (ax, dataset, rows_data) in enumerate(zip(axes, datasets, per_dataset)):
        figures._style(ax)
        ax.grid(False)
        ax.tick_params(axis="x", colors=figures.INK, labelsize=11)
        ax.set_title(dataset, fontsize=13, fontweight="bold", color=CYAN, loc="center", pad=10)
        ax.axvline(0.0, color=BAR_GRAY, linewidth=1.0, zorder=1)

        if col == 0:
            ax.set_yticks(y_positions)
            ax.set_yticklabels(row_labels, fontsize=12, fontweight="bold", color=LABEL_DARK)
            ax.tick_params(axis="y", length=0, pad=6)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False)

        ax.set_xlim(-xlim, xlim)
        ax.set_xticks([-tick_val, 0.0, tick_val])
        ax.set_xticklabels([_format_tick(-tick_val), "0", _format_tick(tick_val)])

        for y, diff, lo, hi in rows_data:
            has_ci = not (math.isnan(lo) or math.isnan(hi))
            significant = has_ci and (lo > 0.0 or hi < 0.0)
            pt_color = HIGHLIGHT if significant else POINT_GRAY
            bar_color = HIGHLIGHT if significant else BAR_GRAY
            txt_color = HIGHLIGHT if significant else TEXT_GRAY

            if has_ci:
                ax.errorbar(
                    diff,
                    y,
                    xerr=[[diff - lo], [hi - diff]],
                    fmt="o",
                    color=pt_color,
                    ecolor=bar_color,
                    elinewidth=2.0,
                    capsize=3.0,
                    capthick=1.5,
                    markersize=7.0,
                    zorder=3,
                )
            else:
                ax.plot(diff, y, marker="o", color=pt_color, markersize=7.0, zorder=3)

            # Value label placed to the left of the point if positive, right if negative,
            # lifted slightly above the CI bar so it never overlaps the error bar.
            if diff >= 0.0:
                tx, ha = diff - dx, "right"
            else:
                tx, ha = diff + dx, "left"
            ax.text(
                tx,
                y - 0.16,
                _format_diff(diff),
                ha=ha,
                va="bottom",
                fontsize=10,
                color=txt_color,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                zorder=4,
            )

    axes[0].set_ylim(-0.75, len(LOO_ORDER) - 0.4)
    axes[0].invert_yaxis()

    _check_font_sizes(fig)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_path.with_suffix(".png")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=DPI, facecolor="white")
    fig.savefig(pdf_path, facecolor="white", metadata={"CreationDate": None})
    return png_path, pdf_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparisons",
        default="results/real/analysis/comparisons.csv",
        help="path to comparisons.csv",
    )
    parser.add_argument(
        "--out",
        default="results/real/analysis/figures/loo_forest",
        help="output path without extension",
    )
    parser.add_argument(
        "--datasets",
        nargs=4,
        choices=DATASETS,
        default=list(DATASETS),
        help="4 datasets in left-to-right order (default: the 4 datasets)",
    )
    args = parser.parse_args(argv)

    comp = pd.read_csv(args.comparisons)
    png_path, pdf_path = plot_loo_forest(comp, args.out, datasets=args.datasets)
    print(f"written {png_path} and {pdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
