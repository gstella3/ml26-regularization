"""Generate the 2x2 learning-curves grid (weighted cross-entropy) for the poster.

Plots B0 (baseline) and the two best MLP configurations on validation for the
four poster datasets (mfeat-factors, cnae-9, adult, bank-marketing), averaged
over all analysed folds and selection seeds, and saves PNG (200 dpi,
2054x1052 px) and PDF to <out> (default: results/real/analysis/figures/curves_grid).
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import regabl  # noqa: F401  (before torch: src/regabl/__init__.py)
from regabl import analysis as an
from regabl import figures, retrain
from regabl.data import DATASETS, N_FOLDS

FIGSIZE = (10.27, 5.26)  # inches -> 2054 x 1052 px at 200 dpi (ratio 1027:526)
DPI = 200
MIN_FONT_PT = 11
XTICKS = (0, 25, 50, 75, 100)
PALETTE = (figures.PAPER, figures.OURS, figures.ORANGE)
YLIMS = {"mfeat-factors": (0.0, 0.6), "cnae-9": (0.0, 0.8)}


def _check_font_sizes(fig):
    """Warn if any visible text artist in `fig` is smaller than MIN_FONT_PT."""
    for text in fig.findobj(match=lambda o: hasattr(o, "get_fontsize") and hasattr(o, "get_text")):
        if text.get_text() and text.get_visible() and text.get_fontsize() < MIN_FONT_PT:
            warnings.warn(
                f"text {text.get_text()!r} has fontsize {text.get_fontsize()} < {MIN_FONT_PT} pt"
            )


def plot_curves_grid(curves_root, tables, out_path, datasets=DATASETS):
    """Build the 2x2 weighted cross-entropy learning curves grid and save PNG + PDF."""
    if len(datasets) != 4:
        raise ValueError(f"expected 4 datasets for 2x2 grid, got {len(datasets)}")

    fig = Figure(figsize=FIGSIZE, dpi=DPI, facecolor="white", layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    summary = tables["summary"]
    winners = tables["winners"]
    folds = tables["folds"]

    for idx, (ax, dataset) in enumerate(zip(axes.flat, datasets)):
        row, col = divmod(idx, 2)
        figures._style(ax)
        ax.tick_params(colors=figures.INK, labelsize=12)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlim(0, 105)
        ax.set_xticks(XTICKS)
        if row == 1:
            ax.set_xlabel("epoch", fontsize=12, color=figures.INK)
        if col == 0:
            ax.set_ylabel("weighted cross-entropy", fontsize=12, color=figures.INK)

        best = [cfg for cfg, _ in figures.best_on_validation(summary, dataset, n=2)]
        configs = [figures.CURVE_REFERENCE, *best]

        ax.set_title(
            dataset,
            fontsize=14,
            fontweight="bold",
            color=figures.INK,
            loc="left",
            pad=18,
        )
        if best:
            ax.text(
                0.0,
                1.02,
                ", ".join(best),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=11,
                color=figures.MUTED,
            )

        for x in figures.RESTARTS:
            ax.axvline(x, color=figures.MUTED, linewidth=0.8, linestyle=":")

        plotted = 0
        for config, color in zip(configs, PALETTE):
            stats = figures.curve_stats(curves_root, dataset, config, folds, winners)
            if stats is None:
                warnings.warn(f"missing curves for {dataset}/{config}")
                continue
            curves, _, _, _ = stats
            epochs = curves["epoch"][0]
            for split, style in (("train", "-"), ("val", "--")):
                mean, sd = curves[f"{split}_loss"]
                ax.plot(epochs, mean, color=color, linestyle=style, linewidth=2)
                low = np.maximum(mean - sd, 0.0)
                high = mean + sd
                ax.fill_between(epochs, low, high, color=color, alpha=0.15, linewidth=0)
            plotted += 1

        if dataset in YLIMS:
            ax.set_ylim(*YLIMS[dataset])

        if plotted == 0:
            ax.text(
                0.5,
                0.5,
                "no curves",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color=figures.MUTED,
            )

    handles = [
        Line2D([], [], color=figures.PAPER, linewidth=2, label="B0 (baseline)"),
        Line2D([], [], color=figures.OURS, linewidth=2, label="best on val"),
        Line2D([], [], color=figures.ORANGE, linewidth=2, label="2nd on val"),
        Line2D([], [], color=figures.INK, linestyle="-", linewidth=2, label="training"),
        Line2D([], [], color=figures.INK, linestyle="--", linewidth=2, label="validation"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=5,
        frameon=False,
        fontsize=12,
    )

    fig.align_ylabels(axes[:, 0])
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
    parser.add_argument("--root", default="results/real", help="folder with raw/ and retrained/")
    parser.add_argument(
        "--curves-all",
        default=None,
        help=f"retrained curves folder (default: <root>/{retrain.FOLDER})",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output path without extension (default: <root>/analysis/figures/curves_grid)",
    )
    parser.add_argument(
        "--datasets",
        nargs=4,
        choices=DATASETS,
        default=list(DATASETS),
        help="4 datasets in row-major order (default: the 4 datasets)",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        choices=range(N_FOLDS),
        default=list(range(N_FOLDS)),
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    curves_all = Path(args.curves_all) if args.curves_all else root / retrain.FOLDER
    out_path = Path(args.out) if args.out else root / "analysis" / "figures" / "curves_grid"

    try:
        tables = an.analyze(root, args.datasets, args.folds)
    except ValueError as error:
        print(f"analysis stopped: {error}", file=sys.stderr)
        return 1

    png_path, pdf_path = plot_curves_grid(curves_all, tables, out_path, datasets=args.datasets)
    print(f"written {png_path} and {pdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
