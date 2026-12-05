"""Tables and figures for the poster. Text is in English (the poster language).

Everything is built from the outputs of analysis.py and results.py. Figures are saved
as PNG and PDF. Colors: blue = ours, gray = paper; orange is the second series in the
curves (always also told apart by labels). Matplotlib's Figure is used directly, so no
display is needed.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from regabl import analysis as an
from regabl import paper
from regabl import results as res
from regabl import selection as sel
from regabl.data import DATASETS

OURS, PAPER, ORANGE = "#257de0", "#8a8a8a", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
POSTER_DATASETS = ("phoneme", "cnae-9")
# Effects highlighted by hypothesis H1.
H1_CELLS = {("mfeat-factors", "SWA"), ("cnae-9", "SWA"), ("cnae-9", "MU")}
RESTARTS = (15, 45)  # end of the first two cosine cycles (epochs)


def _style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path):
    """Save as <path>.png and <path>.pdf; returns the PNG path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    return path.with_suffix(".png")


# ---------------------------------------------------------------- tables

def main_table(summary):
    """Rows: configurations plus the paper's reference methods. Columns: per dataset
    Train, Val, Test (mean ± sd between folds, % balanced accuracy) and Paper
    (Table 2 plain MLP + Table 11 effect, one split, where it exists)."""
    labels = {"B1": "WD", **{f"B0+{r}": r for r in an.SINGLE}}
    rows = {}
    for _, row in summary.iterrows():
        cells = rows.setdefault(row["config"], {})
        d = row["dataset"]
        cells[(d, "Train")] = f"{row['train_bacc']:.1f} ± {row['train_sd_folds']:.1f}"
        cells[(d, "Val")] = f"{row['val_bacc']:.1f} ± {row['val_sd_folds']:.1f}"
        cells[(d, "Test")] = f"{row['test_bacc']:.1f} ± {row['test_sd_folds']:.1f}"
        base = paper.TABLE2[d]["MLP"]
        if row["config"] == "B0":
            cells[(d, "Paper")] = f"{base:.1f}"
        elif row["config"] in labels:
            cells[(d, "Paper")] = f"{base + paper.TABLE11_EFFECTS[d][labels[row['config']]]:.1f}"
    for name, key in (("Paper: MLP", "MLP"), ("Paper: XGBoost", "XGBoost"),
                      ("Paper: MLP + cocktail (13)", "MLP+cocktail")):
        rows[name] = {(d, "Test"): f"{paper.TABLE2[d][key]:.1f}" for d in summary["dataset"].unique()}
    table = pd.DataFrame.from_dict(rows, orient="index").fillna("")
    order = [(d, m) for d in DATASETS for m in ("Train", "Val", "Test", "Paper")
             if (d, m) in table.columns]
    table = table[order]
    table.columns = pd.MultiIndex.from_tuples(order)
    return table


def table_markdown(table):
    header = ["config"] + [f"{d} {m}" for d, m in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name, row in table.iterrows():
        lines.append("| " + " | ".join([name, *row.tolist()]) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- effects

def _interval(ax, x, mean, lo, hi, color, marker):
    ax.errorbar([x], [mean], yerr=[[mean - lo], [hi - mean]], color=color, marker=marker,
                markersize=7, linewidth=1.8, capsize=3, zorder=3)


def plot_effects(comp, path, group="single", with_paper=True, datasets=DATASETS):
    """One panel per dataset: effect of each regularizer, ours (95% interval) and,
    for group 'single', the paper's (± 2 s.e. of the difference)."""
    rows = comp[comp["group"] == group]
    labels = list(dict.fromkeys(rows["label"]))
    fig = Figure(figsize=(4.2 * len(datasets), 3.8), layout="constrained")
    for ax, dataset in zip(fig.subplots(1, len(datasets), squeeze=False)[0], datasets):
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        for i, label in enumerate(labels):
            row = rows[(rows["dataset"] == dataset) & (rows["label"] == label)].iloc[0]
            if with_paper and group == "single":
                effect = paper.TABLE11_EFFECTS[dataset][label]
                half = 2 * paper.SE_DIFFERENCE[dataset]
                _interval(ax, i - 0.15, effect, effect - half, effect + half, PAPER, "s")
                if (dataset, label) in H1_CELLS:
                    ax.axvspan(i - 0.4, i + 0.4, color="#f1f1f1", zorder=0)
            _interval(ax, i + (0.15 if with_paper and group == "single" else 0),
                      row["diff"], row["lo"], row["hi"], OURS, "o")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(dataset, fontsize=12, color=INK)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("effect on balanced accuracy (points)", fontsize=10, color=INK)
    handles = [Line2D([], [], color=OURS, marker="o", label="ours (95% interval)")]
    if with_paper and group == "single":
        handles.append(Line2D([], [], color=PAPER, marker="s", label="paper (± 2 s.e.)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return _save(fig, path)


def plot_cocktail(comp, path, datasets=DATASETS):
    """Top: cocktail gain over B0 (paper 13 regularizers, ours 6). Bottom: change when
    one component is removed from our cocktail, with the ±2 point margin."""
    loo = comp[comp["group"] == "loo"]
    labels = list(dict.fromkeys(loo["label"]))
    n = len(datasets)
    fig = Figure(figsize=(4.2 * n, 6.6), layout="constrained")
    axes = fig.subplots(2, n, squeeze=False, height_ratios=[1, 2.6])
    for col, dataset in enumerate(datasets):
        top, bottom = axes[0][col], axes[1][col]
        row = comp[(comp["dataset"] == dataset) & (comp["label"] == "CT vs B0")].iloc[0]
        effect = paper.TABLE11_EFFECTS[dataset]["COCKTAIL"]
        half = 2 * paper.SE_DIFFERENCE[dataset]
        _style(top)
        top.axhline(0, color=MUTED, linewidth=1)
        _interval(top, 0, effect, effect - half, effect + half, PAPER, "s")
        _interval(top, 1, row["diff"], row["lo"], row["hi"], OURS, "o")
        top.set_xticks([0, 1], ["paper (13)", "ours (6)"])
        top.set_xlim(-0.6, 1.6)
        top.set_title(dataset, fontsize=12, color=INK)
        if col == 0:
            top.set_ylabel("cocktail gain over B0 (points)", fontsize=10, color=INK)
        _style(bottom)
        bottom.axvspan(-an.MARGIN, an.MARGIN, color="#f1f1f1", zorder=0)
        bottom.axvline(0, color=MUTED, linewidth=1)
        for i, label in enumerate(labels):
            r = loo[(loo["dataset"] == dataset) & (loo["label"] == label)].iloc[0]
            bottom.errorbar([r["diff"]], [i], xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]],
                            color=OURS, marker="o", markersize=7, linewidth=1.8, capsize=3, zorder=3)
        names = []
        for label in labels:
            freq = paper.SELECTION_FREQUENCY.get("WD" if label == "L2" else label)
            names.append(label + (f"  (paper {freq:g}%)" if freq else ""))
        bottom.set_yticks(range(len(labels)), names if col == 0 else [""] * len(labels))
        bottom.invert_yaxis()
        bottom.set_xlabel("change when removed (points)", fontsize=10, color=INK)
    handles = [Line2D([], [], color=OURS, marker="o", label="ours (95% interval)"),
               Line2D([], [], color=PAPER, marker="s", label="paper (± 2 s.e.)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return _save(fig, path)


def plot_agreement(paper_comp, path):
    """Our effect against the paper's, one marker shape per dataset, y = x line."""
    fig = Figure(figsize=(5.2, 5.0), layout="constrained")
    ax = fig.subplots()
    _style(ax)
    lim = max(abs(paper_comp[["ours", "paper"]].to_numpy()).max() * 1.1, 1)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, linestyle="--")
    for dataset, marker in zip(DATASETS, ("o", "s", "^", "D")):
        rows = paper_comp[paper_comp["dataset"] == dataset]
        ax.scatter(rows["paper"], rows["ours"], color=OURS, marker=marker, s=46,
                   label=dataset, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("effect in the paper (points)", fontsize=10, color=INK)
    ax.set_ylabel("our effect (points)", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=10)
    return _save(fig, path)


# ---------------------------------------------------------------- curves

def _curve_stats(root, dataset, config, fold):
    """Mean and sd over seeds of the winning combination's curves, plus its
    validation bacc (the final predictor of SE/SWA enters here)."""
    best = sel.winner(res.load_selection_rows(root, dataset, config, fold))
    rows = [r for r in res.read_curves(root, dataset, config, fold)
            if sel.params_key(r["params"]) == best["key"]]
    if not rows:
        return None
    curves = {name: np.array([r[name] for r in rows], dtype=float) * 1.0
              for name in res.CURVE_KEYS}
    return {name: (np.nanmean(v, axis=0), np.nanstd(v, axis=0, ddof=1) if len(v) > 1
                   else np.zeros(v.shape[1])) for name, v in curves.items()}, best


def plot_curves(root, dataset, fold, path, configs=("B1", "CT")):
    """Loss and balanced accuracy per epoch, training (solid) and validation (dashed)."""
    colors = dict(zip(configs, (OURS, ORANGE)))
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric, title in zip(axes, ("loss", "bacc"), ("weighted cross-entropy", "balanced accuracy")):
        _style(ax)
        ax.set_title(f"{dataset}, fold {fold}: {title}", fontsize=11, color=INK)
        ax.set_xlabel("epoch", fontsize=10, color=INK)
        for x in RESTARTS:
            ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=":")
    found = False
    for config in configs:
        stats = _curve_stats(root, dataset, config, fold)
        if stats is None:
            warnings.warn(f"no curves for {dataset}/{config}/fold{fold}")
            continue
        found = True
        curves, best = stats
        for ax, metric in zip(axes, ("loss", "bacc")):
            for split, style in (("train", "-"), ("val", "--")):
                mean, sd = curves[f"{split}_{metric}"]
                epochs = np.arange(1, len(mean) + 1)
                ax.plot(epochs, mean, color=colors[config], linestyle=style, linewidth=2)
                ax.fill_between(epochs, mean - sd, mean + sd, color=colors[config], alpha=0.15, linewidth=0)
            if metric == "bacc":
                ax.scatter([len(mean)], [best["val_bacc"]], color=colors[config], marker="D",
                           s=40, zorder=4)
    if not found:
        raise ValueError(f"no curves at all for {dataset} fold {fold}")
    handles = [Line2D([], [], color=colors[c], linewidth=2, label=c) for c in configs]
    handles += [Line2D([], [], color=INK, linestyle="-", label="training"),
                Line2D([], [], color=INK, linestyle="--", label="validation"),
                Line2D([], [], color=MUTED, marker="D", linestyle="", label="final predictor (val)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=10)
    return _save(fig, path)


# ------------------------------------------------------------------ all

def make_all(root, out, fold=1, summary=None, comp=None, paper_comp=None):
    """Write the poster figures to <out>/poster and the others to <out>/extra.

    `fold` is the fold used for the learning curves (0-based; the proposal's "turn 1").
    Curves are skipped, with a warning, if they were not saved.
    """
    out = Path(out)
    table = res.load_all(root)
    wins = an.winners(root)
    summary = an.summarize(table, wins) if summary is None else summary
    comp = an.compare_all(table) if comp is None else comp
    paper_comp = an.paper_comparison(comp) if paper_comp is None else paper_comp
    written = []
    main = main_table(summary)
    (out / "poster").mkdir(parents=True, exist_ok=True)
    (out / "poster" / "main_table.md").write_text(table_markdown(main))
    main.to_csv(out / "poster" / "main_table.csv")
    written.append(plot_effects(comp, out / "poster" / "effects"))
    written.append(plot_cocktail(comp, out / "poster" / "cocktail_loo"))
    written.append(plot_agreement(paper_comp, out / "extra" / "agreement"))
    written.append(plot_effects(comp, out / "extra" / "effects_vs_B1", group="vs_B1"))
    for dataset in DATASETS:
        folder = "poster" if dataset in POSTER_DATASETS else "extra"
        try:
            written.append(plot_curves(root, dataset, fold, out / folder / f"curves_{dataset}"))
        except ValueError as error:
            warnings.warn(str(error))
    return written
