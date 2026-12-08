"""Tables and figures from the analysis. Text is in English (the poster language).

Everything is built from the tables of analysis.analyze() and from the saved curves.
Figures are saved as PNG and PDF (vector, for printing). Colors: blue = ours, gray =
paper; orange is the second series in the curves (always also told apart by labels). In the
effects matrix, blue/orange mean better/worse than B0 instead.
Matplotlib's Figure is used directly, so no display is needed. make_all writes every
table and figure in one folder. plot_effects, plot_xgb and plot_agreement show part of
plot_overview, one figure each: make_all does not write them.
"""
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from regabl import analysis as an
from regabl import paper
from regabl import results as res
from regabl import search
from regabl import train as tr
from regabl.data import DATASETS

OURS, PAPER, ORANGE = "#257de0", "#8a8a8a", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CURVE_CONFIGS = ("B1", "CT")
RESTARTS = tr.SNAPSHOT_EPOCHS[:-1]  # end of the first two cosine cycles (epochs)
# Reference rows of the main table: the paper's Table 2 (one split).
PAPER_ROWS = {"Paper: MLP": "MLP", "Paper: XGBoost": "XGBoost",
              "Paper: MLP + cocktail (13)": "MLP+cocktail"}
# Rows of the compact table on the poster, fixed before the experiments: baselines, each
# regularizer on B0 (as in the paper's Table 11), cocktail, XGBoost, then the paper's rows.
COMPACT_ROWS = ("B0", "B1", "B0+L2", "B0+DO", "B0+BN", "B0+SE", "B0+SWA", "B0+MU", "CT", "XGB",
                *PAPER_ROWS)
TABLE_NOTE = ("Balanced accuracy (%), mean ± sd between folds. [n/N]: only n of the N "
              "folds have a value (no winner, or every final run diverged). Paper: one "
              "split; for B0+X, the plain MLP of Table 2 plus the effect of X in Table 11.")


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


def _datasets(frame, datasets=None):
    """Datasets of `frame` in the usual order (or those asked)."""
    found = set(frame["dataset"])
    return [d for d in (DATASETS if datasets is None else datasets) if d in found]


# ---------------------------------------------------------------- tables

def paper_value(dataset, config):
    """Paper value for the row of `config`: plain MLP (Table 2) plus the effect of the
    regularizer (Table 11). None for configurations without a counterpart."""
    base = paper.TABLE2[dataset]["MLP"]
    if config == "B0":
        return base
    if config == "B0+L2":
        return base + paper.TABLE11_EFFECTS[dataset]["WD"]
    if config.startswith("B0+"):
        return base + paper.TABLE11_EFFECTS[dataset][config[3:]]
    return None


def _cell(mean, sd, n, expected):
    if n == 0 or math.isnan(mean):
        return "n/a"
    text = f"{mean:.1f}" + ("" if math.isnan(sd) else f" ± {sd:.1f}")
    return text + (f" [{n}/{expected}]" if n < expected else "")


def main_table(summary, configs=None, compact=False):
    """Rows: configurations, then the paper's reference rows (PAPER_ROWS).

    Columns, per dataset: Train, Val, Test (mean ± sd between folds) and Paper; with
    `compact`, only Test and Paper. `configs`: the rows to keep, in order (names of
    configurations or of PAPER_ROWS); default all.
    """
    names = list(dict.fromkeys(summary["config"]))
    wanted = names + list(PAPER_ROWS) if configs is None else list(configs)
    unknown = [name for name in wanted if name not in names and name not in PAPER_ROWS]
    if unknown:
        raise ValueError(f"unknown rows {unknown}: use configurations or {list(PAPER_ROWS)}")
    datasets = _datasets(summary)
    columns = [(d, c) for d in datasets
               for c in (("Test", "Paper") if compact else ("Train", "Val", "Test", "Paper"))]
    rows = []
    for name in wanted:
        cells = {}
        for d in datasets:
            if name in PAPER_ROWS:
                cells[(d, "Test")] = f"{paper.TABLE2[d][PAPER_ROWS[name]]:.1f}"
                continue
            s = summary[(summary["dataset"] == d) & (summary["config"] == name)].iloc[0]
            expected = int(s["n_folds_expected"])
            with_winner = expected - int(s["folds_without_winner"])
            cells[(d, "Train")] = _cell(s["train_bacc"], s["train_sd_folds"], with_winner, expected)
            cells[(d, "Val")] = _cell(s["val_bacc"], s["val_sd_folds"], with_winner, expected)
            cells[(d, "Test")] = _cell(s["test_bacc"], s["test_sd_folds"], int(s["n_folds"]),
                                       expected)
            value = paper_value(d, name)
            if value is not None:
                cells[(d, "Paper")] = f"{value:.1f}"
        rows.append([cells.get(column, "") for column in columns])
    return pd.DataFrame(rows, index=wanted, columns=pd.MultiIndex.from_tuples(columns))


def table_markdown(table, note=None):
    header = ["config"] + [f"{d} {m}" for d, m in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name, row in table.iterrows():
        lines.append("| " + " | ".join([name, *row.tolist()]) + " |")
    if note:
        lines += ["", note]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- effects

def _interval(ax, x, mean, lo, hi, color, marker):
    """A point with its interval; only the point if there is no interval."""
    if mean is None or math.isnan(mean):
        return
    if math.isnan(lo) or math.isnan(hi):
        ax.plot([x], [mean], color=color, marker=marker, markersize=7, linestyle="", zorder=3)
        return
    ax.errorbar([x], [mean], yerr=[[mean - lo], [hi - mean]], color=color, marker=marker,
                markersize=7, linewidth=1.8, capsize=3, zorder=3)


def _row(rows, dataset, label):
    found = rows[(rows["dataset"] == dataset) & (rows["label"] == label)]
    return found.iloc[0] if len(found) else None


def plot_effects(comp, path, group="single", datasets=None):
    """One panel per dataset: effect of each regularizer, ours (95% interval) and,
    for group 'single', the paper's (± 2 s.e. of the difference), with the three
    effects of H1 shaded."""
    rows = comp[comp["group"] == group]
    labels = list(dict.fromkeys(rows["label"]))
    datasets = _datasets(rows, datasets)
    with_paper = group == "single"
    fig = Figure(figsize=(4.2 * len(datasets), 3.8), layout="constrained")
    for ax, dataset in zip(fig.subplots(1, len(datasets), squeeze=False)[0], datasets):
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        for i, label in enumerate(labels):
            row = _row(rows, dataset, label)
            if with_paper:
                effect = paper.TABLE11_EFFECTS[dataset][label]
                half = 2 * paper.SE_DIFFERENCE[dataset]
                _interval(ax, i - 0.15, effect, effect - half, effect + half, PAPER, "s")
                if (dataset, label) in an.H1_EFFECTS:
                    ax.axvspan(i - 0.4, i + 0.4, color="#f1f1f1", zorder=0)
            if row is not None:
                _interval(ax, i + (0.15 if with_paper else 0), row["diff"], row["lo"],
                          row["hi"], OURS, "o")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(dataset, fontsize=12, color=INK)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("effect on balanced accuracy (points)", fontsize=10, color=INK)
    handles = [Line2D([], [], color=OURS, marker="o", label="ours (95% interval)")]
    if with_paper:
        handles.append(Line2D([], [], color=PAPER, marker="s", label="paper (± 2 s.e.)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return _save(fig, path)


MATRIX_CLIP = 10  # points: the color saturates beyond +-10 (the numbers are printed)
# (group, label) of analysis.pairs(): B0+L2 (the paper's WD), B0+X, then CT - B0
MATRIX_ROWS = (("single", "WD"), *(("single", r) for r in an.SINGLE), ("cocktail", "CT vs B0"))


def _signed(value):
    """+1.3, -0.4; 0.0 without a sign when it rounds to zero."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def plot_matrix(comp, hyp, path, n_folds, datasets=None):
    """Effect of each regularizer on B0, and of the cocktail, as a matrix (rows: B0+X and
    CT; columns: datasets), like the paper's Table 11. Each cell: our effect, its 95%
    interval and the paper's effect; color = our effect (blue better than B0, orange
    worse); the five cells of H1 and H2 are framed, with their outcome."""
    cmap = LinearSegmentedColormap.from_list("effect", [ORANGE, "white", OURS])
    norm = TwoSlopeNorm(vmin=-MATRIX_CLIP, vcenter=0, vmax=MATRIX_CLIP)
    outcomes = {(r["dataset"], r["comparison"]): f"{r['hypothesis']}: {r['outcome']}"
                for _, r in hyp.iterrows()}
    rows = comp[comp["group"].isin(["single", "cocktail"])]
    datasets = _datasets(rows, datasets)
    fig = Figure(figsize=(1.4 + 2.0 * len(datasets), 6.6), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, len(datasets))
    ax.set_ylim(len(MATRIX_ROWS) + 0.25, 0)
    ax.axis("off")
    for j, dataset in enumerate(datasets):
        ax.text(j + 0.5, -0.1, dataset, ha="center", va="bottom", fontsize=11, color=INK)
    for i, (group, label) in enumerate(MATRIX_ROWS):
        cocktail = group == "cocktail"
        y = i + (0.25 if cocktail else 0)  # the cocktail row stands apart
        name = "CT" if cocktail else "B0+L2" if label == "WD" else f"B0+{label}"
        ax.text(-0.06, y + 0.5, name, ha="right", va="center", fontsize=11, color=INK)
        for j, dataset in enumerate(datasets):
            row = _row(rows[rows["group"] == group], dataset, label)
            effect = paper.TABLE11_EFFECTS[dataset]["COCKTAIL" if cocktail else label]
            comparison = "CT - B0" if cocktail else f"B0+{label} - B0"
            tag = outcomes.get((dataset, comparison)) if an.hypothesis_of(
                dataset, group, label) else None
            diff = math.nan if row is None else row["diff"]
            known = not math.isnan(diff)
            color = cmap(norm(np.clip(diff, -MATRIX_CLIP, MATRIX_CLIP))) if known else "#f2f2f2"
            ax.add_patch(Rectangle((j + 0.03, y + 0.04), 0.94, 0.92, facecolor=color,
                                   edgecolor=INK if tag else "none", linewidth=1.6 if tag else 0))
            dark = known and abs(diff) > 0.7 * MATRIX_CLIP
            ink, muted = ("white", "white") if dark else (INK, MUTED)
            if tag:
                ax.text(j + 0.08, y + 0.15, tag, ha="left", va="center", fontsize=8,
                        color=ink, fontweight="bold")
            ax.text(j + 0.5, y + 0.4, _signed(diff) if known else "n/a", ha="center",
                    va="center", fontsize=13, color=ink)
            if known and not math.isnan(row["lo"]):
                second = f"[{_signed(row['lo'])}, {_signed(row['hi'])}]"
            else:
                second = "no interval" if known else ""
            if row is not None and 0 < row["n_folds"] < n_folds:
                second += f" ({row['n_folds']}/{n_folds} folds)"
            ax.text(j + 0.5, y + 0.63, second, ha="center", va="center", fontsize=8.5, color=ink)
            ax.text(j + 0.5, y + 0.83, f"paper {_signed(effect)}", ha="center", va="center",
                    fontsize=8.5, color=muted)
    ax.plot([0, len(datasets)], [len(MATRIX_ROWS) - 1 + 0.125] * 2, color=MUTED, linewidth=0.8)
    fig.text(0.5, 0, "Each cell: our effect vs B0 (points of balanced accuracy), its 95% "
             "interval, the paper's effect (Table 11; its cocktail has 13 regularizers, ours 6)."
             f"\nBlue: better than B0, orange: worse (color capped at ±{MATRIX_CLIP}). Framed: "
             f"H1 and H2, outcome with margin ±{an.MARGIN:g}.", ha="center", va="top",
             fontsize=9, color=MUTED)
    return _save(fig, path)


def plot_cocktail(comp, path, datasets=None):
    """Top: cocktail gain over B0 (paper 13 regularizers, ours 6). Bottom: change when
    one component is removed from our cocktail (exploratory: no margin drawn), with
    how often the paper's search picks it."""
    loo = comp[comp["group"] == "loo"]
    gains = comp[comp["group"] == "cocktail"]
    labels = list(dict.fromkeys(loo["label"]))
    datasets = _datasets(loo, datasets)
    n = len(datasets)
    fig = Figure(figsize=(4.2 * n, 6.6), layout="constrained")
    axes = fig.subplots(2, n, squeeze=False, height_ratios=[1, 2.6])
    for col, dataset in enumerate(datasets):
        top, bottom = axes[0][col], axes[1][col]
        effect = paper.TABLE11_EFFECTS[dataset]["COCKTAIL"]
        half = 2 * paper.SE_DIFFERENCE[dataset]
        _style(top)
        top.axhline(0, color=MUTED, linewidth=1)
        _interval(top, 0, effect, effect - half, effect + half, PAPER, "s")
        row = _row(gains, dataset, "CT vs B0")
        if row is not None:
            _interval(top, 1, row["diff"], row["lo"], row["hi"], OURS, "o")
        top.set_xticks([0, 1], ["paper (13)", "ours (6)"])
        top.set_xlim(-0.6, 1.6)
        top.set_title(dataset, fontsize=12, color=INK)
        if col == 0:
            top.set_ylabel("cocktail gain over B0 (points)", fontsize=10, color=INK)
        _style(bottom)
        bottom.axvline(0, color=MUTED, linewidth=1)
        for i, label in enumerate(labels):
            r = _row(loo, dataset, label)
            if r is None or math.isnan(r["diff"]):
                continue
            if math.isnan(r["lo"]):
                bottom.plot([r["diff"]], [i], color=OURS, marker="o", markersize=7, zorder=3)
            else:
                bottom.errorbar([r["diff"]], [i], xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]],
                                color=OURS, marker="o", markersize=7, linewidth=1.8, capsize=3,
                                zorder=3)
        names = []
        for label in labels:
            freq = paper.SELECTION_FREQUENCY.get("WD" if label == "L2" else label)
            names.append(label + (f"  (paper {freq:g}%)" if freq else ""))
        bottom.set_yticks(range(len(labels)), names if col == 0 else [""] * len(labels))
        bottom.set_ylim(len(labels) - 0.5, -0.5)
        bottom.set_xlabel("change when removed (points)", fontsize=10, color=INK)
    handles = [Line2D([], [], color=OURS, marker="o", label="ours (95% interval)"),
               Line2D([], [], color=PAPER, marker="s", label="paper (± 2 s.e.)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return _save(fig, path)


def plot_xgb(comp, path, datasets=None):
    """One panel per dataset: CT - XGB and B1 - XGB on the same folds (95% interval).
    Next to CT - XGB, in gray, MLP + cocktail - XGBoost of the paper's Table 2 (one
    split, 13 regularizers, ± 2 s.e. of the difference): a qualitative reference."""
    rows = comp[comp["group"] == "xgb"]
    datasets = _datasets(rows, datasets)
    fig = Figure(figsize=(3.2 * len(datasets), 3.8), layout="constrained")
    for ax, dataset in zip(fig.subplots(1, len(datasets), squeeze=False)[0], datasets):
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        effect = paper.TABLE2[dataset]["MLP+cocktail"] - paper.TABLE2[dataset]["XGBoost"]
        half = 2 * paper.SE_DIFFERENCE[dataset]
        _interval(ax, -0.15, effect, effect - half, effect + half, PAPER, "s")
        for x, label in ((0.15, "CT vs XGB"), (1, "B1 vs XGB")):
            row = _row(rows, dataset, label)
            if row is not None:
                _interval(ax, x, row["diff"], row["lo"], row["hi"], OURS, "o")
        ax.set_xticks([0, 1], ["CT − XGB", "B1 − XGB"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(dataset, fontsize=12, color=INK)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("difference in balanced accuracy (points)", fontsize=10, color=INK)
    handles = [Line2D([], [], color=OURS, marker="o", label="ours, same folds (95% interval)"),
               Line2D([], [], color=PAPER, marker="s",
                      label="paper: MLP + cocktail (13) − XGBoost (± 2 s.e.)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return _save(fig, path)


def plot_agreement(paper_comp, path):
    """Our effect against the paper's, one marker shape per dataset, y = x line."""
    fig = Figure(figsize=(5.2, 5.0), layout="constrained")
    ax = fig.subplots()
    _style(ax)
    values = paper_comp[["ours", "paper"]].to_numpy(dtype=float)
    lim = max(np.nanmax(np.abs(values)) * 1.1 if np.isfinite(values).any() else 0, 1)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, linestyle="--")
    for dataset, marker in zip(DATASETS, ("o", "s", "^", "D")):
        rows = paper_comp[paper_comp["dataset"] == dataset]
        if len(rows):
            ax.scatter(rows["paper"], rows["ours"], color=OURS, marker=marker, s=46,
                       label=dataset, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("effect in the paper (points)", fontsize=10, color=INK)
    ax.set_ylabel("our effect (points)", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=10)
    return _save(fig, path)


# ---------------------------------------------------------------- curves

def _winner(wins, dataset, config, fold):
    found = wins[(wins["dataset"] == dataset) & (wins["config"] == config)
                 & (wins["fold"] == fold) & wins["winner"]]
    return found.iloc[0] if len(found) else None


def _folds(folds):
    return [folds] if isinstance(folds, (int, np.integer)) else list(folds)


def _fold_label(folds):
    folds = _folds(folds)
    return f"fold {folds[0]}" if len(folds) == 1 else f"mean over {len(folds)} folds"


def curve_stats(root, dataset, config, folds, wins):
    """Curves of the winner of `config` in one fold or in each of `folds`: mean and sd per
    epoch over all their selection runs (4 seeds per fold), the mean over those folds of
    the winner's validation balanced accuracy (fraction: the final predictor of SE/SWA),
    the number of runs and of folds used. Folds without a winner or curves are left out;
    None if no fold has them."""
    rows, finals = [], []
    for fold in _folds(folds):
        winner = _winner(wins, dataset, config, fold)
        if winner is None:
            continue
        key = search.frozen(winner["params"])
        found = [r for r in res.read_curves(root, dataset, config, fold)
                 if search.frozen(r["params"]) == key]
        if found:
            rows += found
            finals.append(winner["val_bacc"] / 100)
    if not rows:
        return None
    length = min(len(r[res.CURVE_KEYS[0]]) for r in rows)
    curves = {name: np.array([r[name][:length] for r in rows], dtype=float)
              for name in res.CURVE_KEYS}
    stats = {name: (np.nanmean(v, axis=0),
                    np.nanstd(v, axis=0, ddof=1) if len(v) > 1 else np.zeros(length))
             for name, v in curves.items()}
    return stats, float(np.mean(finals)), len(rows), len(finals)


def plot_curves(root, dataset, folds, path, wins, configs=CURVE_CONFIGS):
    """Loss and balanced accuracy per epoch of the winners in one fold or in each of
    `folds`, training (solid) and validation (dashed): mean ± sd over their selection
    runs (4 seeds per fold); restarts dotted."""
    colors = dict(zip(configs, (OURS, ORANGE)))
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, title in zip(axes, ("weighted cross-entropy", "balanced accuracy")):
        _style(ax)
        ax.set_title(f"{dataset}, {_fold_label(folds)}: {title}", fontsize=11, color=INK)
        ax.set_xlabel("epoch", fontsize=10, color=INK)
        for x in RESTARTS:
            ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=":")
    found, n_all = [], len(_folds(folds))
    for config in configs:
        stats = curve_stats(root, dataset, config, folds, wins)
        if stats is None:
            warnings.warn(f"no curves for {dataset}/{config}, {_fold_label(folds)}")
            continue
        curves, final_val, _, n_folds = stats
        found.append(config if n_folds == n_all else f"{config} ({n_folds}/{n_all} folds)")
        for ax, metric in zip(axes, ("loss", "bacc")):
            for split, style in (("train", "-"), ("val", "--")):
                mean, sd = curves[f"{split}_{metric}"]
                epochs = np.arange(1, len(mean) + 1)
                ax.plot(epochs, mean, color=colors[config], linestyle=style, linewidth=2)
                # the band stays within the possible values: loss >= 0, accuracy <= 1
                high = np.minimum(mean + sd, 1) if metric == "bacc" else mean + sd
                ax.fill_between(epochs, np.maximum(mean - sd, 0), high, color=colors[config],
                                alpha=0.15, linewidth=0)
            if metric == "bacc":
                ax.scatter([len(mean)], [final_val], color=colors[config], marker="D", s=40,
                           zorder=4)
    if not found:
        raise ValueError(f"no curves at all for {dataset}, {_fold_label(folds)}")
    handles = [Line2D([], [], color=colors[c.split()[0]], linewidth=2, label=c) for c in found]
    handles += [Line2D([], [], color=INK, linestyle="-", label="training"),
                Line2D([], [], color=INK, linestyle="--", label="validation"),
                Line2D([], [], color=MUTED, marker="D", linestyle="",
                       label="final predictor (val)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=10)
    return _save(fig, path)


# ------------------------------------------------------- compact overviews

OVERVIEW_REGS = ("L2", "DO", "BN", "SE", "SWA", "MU")
OVERVIEW_NAMES = {"L2": "L2 (weight decay)", "DO": "Dropout", "BN": "Batch norm",
                  "SE": "Snapshot ens.", "SWA": "SWA", "MU": "Mix-Up"}
# (group of analysis.pairs(), column title): each regularizer added to B0, added to B1,
# and its contribution inside the cocktail
OVERVIEW_CONTEXTS = (("single", "added to B0"), ("vs_B1", "added to B1"), ("loo", "inside CT"))
# whole-model comparisons: (group, label, row title, subtitle)
OVERVIEW_MODELS = (("baseline", "B1 vs B0", "B1 − B0", "L2 tuned (λ ≥ 0)"),
                   ("cocktail", "CT vs B0", "CT − B0", "cocktail vs plain"),
                   ("cocktail", "CT vs B1", "CT − B1", "cocktail vs L2 only"),
                   ("xgb", "CT vs XGB", "CT − XGB", "cocktail vs XGBoost"),
                   ("xgb", "B1 vs XGB", "B1 − XGB", "L2 only vs XGBoost"))


def _overview_cell(ax, x, y, width, values, paper_value, tag, colors, note=None, big=11):
    """One cell of plot_overview: difference, 95% interval, paper value, H1/H2 tag."""
    cmap, norm = colors
    value, lo, hi = values
    known = value is not None and not math.isnan(value)
    color = cmap(norm(np.clip(value, -MATRIX_CLIP, MATRIX_CLIP))) if known else "#f2f2f2"
    ax.add_patch(Rectangle((x + 0.03, y + 0.04), width - 0.06, 0.92, facecolor=color,
                           edgecolor=INK if tag else "none", linewidth=1.5 if tag else 0))
    dark = known and abs(value) > 0.7 * MATRIX_CLIP
    ink, muted = ("white", "white") if dark else (INK, MUTED)
    center = x + width / 2
    if tag:
        ax.text(x + 0.08, y + 0.15, tag, ha="left", va="center", fontsize=6.5, color=ink,
                fontweight="bold")
    if not known:
        ax.text(center, y + 0.5, note or "n/a", ha="center", va="center", fontsize=7.5,
                color=MUTED)
        return
    ax.text(center, y + (0.4 if tag else 0.36), _signed(value), ha="center", va="center",
            fontsize=big, color=ink)
    if lo is not None and not math.isnan(lo):
        ax.text(center, y + 0.63, f"[{_signed(lo)}, {_signed(hi)}]", ha="center",
                va="center", fontsize=6.8, color=ink)
    if paper_value is not None:
        ax.text(center, y + 0.84, f"paper {_signed(paper_value)}", ha="center", va="center",
                fontsize=6.8, color=muted)


def plot_overview(comp, hyp, path, datasets=None):
    """Every comparison of the analysis in one matrix. Top: each regularizer X added to
    B0, added to B1, and inside the cocktail as CT − (CT without X), the opposite sign
    of the leave-one-out figure, so that blue always means "X helps". Bottom: the
    whole-model comparisons. Paper values where the paper has one (Table 11, Table 2);
    H1 and H2 framed with their outcome; the other cells are exploratory."""
    colors = (LinearSegmentedColormap.from_list("effect", [ORANGE, "white", OURS]),
              TwoSlopeNorm(vmin=-MATRIX_CLIP, vcenter=0, vmax=MATRIX_CLIP))
    outcomes = {(r["dataset"], r["comparison"]): f"{r['hypothesis']}: {r['outcome']}"
                for _, r in hyp.iterrows()}
    datasets = _datasets(comp, datasets)
    step = 3.25  # columns of one dataset, plus the gap to the next
    width = len(datasets) * step - 0.25
    bottom = len(OVERVIEW_REGS) + 0.8
    height = bottom + len(OVERVIEW_MODELS)
    fig = Figure(figsize=(1.9 + 1.12 * width, 1.0 + 0.62 * height), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(-2.0, width)
    ax.set_ylim(height + 0.05, -1.0)
    ax.axis("off")
    for j, dataset in enumerate(datasets):
        x0 = j * step
        ax.text(x0 + 1.5, -0.62, dataset, ha="center", va="center", fontsize=11, color=INK)
        for k, (group, title) in enumerate(OVERVIEW_CONTEXTS):
            ax.text(x0 + k + 0.5, -0.2, title, ha="center", va="center", fontsize=7.5,
                    color=MUTED)
            for i, reg in enumerate(OVERVIEW_REGS):
                label = "WD" if (group == "single" and reg == "L2") else reg
                row = _row(comp[comp["group"] == group], dataset, label)
                if row is None:  # B1 already tunes L2
                    _overview_cell(ax, x0 + k, i, 1, (None, None, None), None, None, colors,
                                   note="in B1" if group == "vs_B1" else None)
                    continue
                values = (row["diff"], row["lo"], row["hi"])
                if group == "loo":  # (CT − X) − CT  ->  CT − (CT − X)
                    values = (-row["diff"], -row["hi"], -row["lo"])
                single = group == "single"
                effect = paper.TABLE11_EFFECTS[dataset][label] if single else None
                tag = outcomes.get((dataset, f"B0+{label} - B0")) if single else None
                _overview_cell(ax, x0 + k, i, 1, values, effect, tag, colors)
        for i, (group, label, _, _) in enumerate(OVERVIEW_MODELS):
            row = _row(comp[comp["group"] == group], dataset, label)
            effect = tag = None
            if label == "CT vs B0":
                effect = paper.TABLE11_EFFECTS[dataset]["COCKTAIL"]
                tag = outcomes.get((dataset, "CT - B0"))
            elif label == "CT vs XGB":
                effect = paper.TABLE2[dataset]["MLP+cocktail"] - paper.TABLE2[dataset]["XGBoost"]
            values = (None, None, None) if row is None else (row["diff"], row["lo"], row["hi"])
            _overview_cell(ax, x0, bottom + i, 3, values, effect, tag, colors, big=12)
    for i, reg in enumerate(OVERVIEW_REGS):
        ax.text(-0.08, i + 0.5, OVERVIEW_NAMES[reg], ha="right", va="center", fontsize=9.5,
                color=INK)
    for i, (_, _, title, subtitle) in enumerate(OVERVIEW_MODELS):
        ax.text(-0.08, bottom + i + 0.38, title, ha="right", va="center", fontsize=9.5,
                color=INK)
        ax.text(-0.08, bottom + i + 0.66, subtitle, ha="right", va="center", fontsize=7,
                color=MUTED)
    ax.plot([-1.9, width], [bottom - 0.4] * 2, color=MUTED, linewidth=0.8)
    fig.text(0.5, 0, "Test balanced accuracy, difference in points (mean over the folds) and "
             "95% interval (Nadeau-Bengio). Blue: the first model / the regularizer helps; "
             f"orange: it hurts (color capped at ±{MATRIX_CLIP}).\n'inside CT' = CT − (CT "
             "without X); the leave-one-out figure shows the opposite sign. Paper: Table 11 "
             "(effect on the plain MLP; its cocktail has 13 regularizers, ours 6) and Table 2 "
             "(one split).\nFramed: H1 and H2 with their outcome (margin "
             f"±{an.MARGIN:g}); every other cell is exploratory, without a verdict.",
             ha="center", va="top", fontsize=8, color=MUTED)
    return _save(fig, path)


SCORE_ROWS = ("B0", "B1", "CT", "XGB",
              "B0+L2", "B0+DO", "B0+BN", "B0+SE", "B0+SWA", "B0+MU",
              "B1+DO", "B1+BN", "B1+SE", "B1+SWA", "B1+MU",
              "CT-L2", "CT-DO", "CT-BN", "CT-SE", "CT-SWA", "CT-MU")
SCORE_BREAKS = (4, 10, 15, 21)  # a line after these rows


def plot_scores(summary, path, datasets=None):
    """Test balanced accuracy of every configuration (mean ± sd between folds), one panel
    per dataset, with the paper's value of the same row in gray (Table 2, plus the
    effect of Table 11 for B0+X) and the paper's three reference models. The x range
    follows our values: a paper value far outside it is drawn at the edge, with its
    number."""
    datasets = _datasets(summary, datasets)
    refs = [(f"paper: {name[len('Paper: '):]}", key) for name, key in PAPER_ROWS.items()]
    labels = [*SCORE_ROWS, *(name for name, _ in refs)]
    fig = Figure(figsize=(3.6 * len(datasets) + 1.2, 8.6), layout="constrained")
    axes = fig.subplots(1, len(datasets), sharey=True, squeeze=False)[0]
    for ax, dataset in zip(axes, datasets):
        _style(ax)
        ax.grid(False, axis="y")
        rows = summary[summary["dataset"] == dataset].set_index("config")
        ours = rows.loc[[c for c in SCORE_ROWS if c in rows.index]]
        spread = ours["test_sd_folds"].fillna(0)
        lo, hi = (ours["test_bacc"] - spread).min(), (ours["test_bacc"] + spread).max()
        papers = [paper_value(dataset, c) for c in SCORE_ROWS]
        papers += [paper.TABLE2[dataset][key] for _, key in refs]
        near = [v for v in papers if v is not None and lo - 4 <= v <= hi + 4]
        left, right = min([lo, *near]) - 0.6, max([hi, *near]) + 0.6
        ax.set_xlim(left, right)

        def mark(value, y):
            if left <= value <= right:
                ax.plot(value, y, "s", color=PAPER, markersize=5, alpha=0.9)
                return
            edge, sign = (left, 1) if value < left else (right, -1)
            ax.plot(edge, y, "<" if sign > 0 else ">", color=PAPER, markersize=6,
                    clip_on=False)
            ax.text(edge + sign * 0.04 * (right - left), y, f"paper {value:.1f}",
                    ha="left" if sign > 0 else "right", va="center", fontsize=7.5,
                    color=MUTED)

        if "B0" in rows.index:
            ax.axvline(rows.loc["B0", "test_bacc"], color=MUTED, linewidth=0.8, linestyle=":")
        for y, config in enumerate(SCORE_ROWS):
            if config not in rows.index:
                continue
            row = rows.loc[config]
            mean, sd, n = row["test_bacc"], row["test_sd_folds"], int(row["n_folds"])
            if n > 0 and not math.isnan(mean):
                color = ORANGE if config == an.XGB else OURS
                if not math.isnan(sd):
                    ax.plot([mean - sd, mean + sd], [y, y], color=color, linewidth=1.6)
                ax.plot(mean, y, "o", color=color, markersize=5.5)
                if n < row["n_folds_expected"]:
                    ax.text(mean + (0 if math.isnan(sd) else sd) + 0.02 * (right - left), y,
                            f"{n}/{int(row['n_folds_expected'])} folds", va="center",
                            fontsize=7, color=MUTED)
            else:
                ax.text((left + right) / 2, y, "n/a", ha="center", va="center", fontsize=8,
                        color=MUTED)
            value = paper_value(dataset, config)
            if value is not None:
                mark(value, y)
        for k, (_, key) in enumerate(refs):
            mark(paper.TABLE2[dataset][key], len(SCORE_ROWS) + k)
        for b in SCORE_BREAKS:
            ax.axhline(b - 0.5, color=GRID, linewidth=1.2)
        ax.set_title(dataset, fontsize=12, color=INK)
        ax.set_xlabel("test balanced accuracy (%)", fontsize=10, color=INK)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - 0.5, -0.5)
    handles = [Line2D([], [], color=OURS, marker="o", label="MLP: mean ± sd between folds"),
               Line2D([], [], color=ORANGE, marker="o", label="XGBoost (our protocol)"),
               Line2D([], [], color=PAPER, marker="s", linestyle="",
                      label="paper (Table 2, + Table 11 for B0+X; one split)"),
               Line2D([], [], color=MUTED, linestyle=":", label="our B0")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    return _save(fig, path)


# rows of the curves of every configuration: B0 + X, B1 + X, CT − X (None: B1 tunes L2)
CURVE_GRID = (("B0", "B0+L2", "B0+DO", "B0+BN", "B0+SE", "B0+SWA", "B0+MU"),
              ("B1", None, "B1+DO", "B1+BN", "B1+SE", "B1+SWA", "B1+MU"),
              ("CT", "CT-L2", "CT-DO", "CT-BN", "CT-SE", "CT-SWA", "CT-MU"))
CURVE_METRICS = (("bacc", "balanced accuracy"), ("loss", "weighted cross-entropy"))


def _curve_panel(ax, metric, found, base):
    for x in RESTARTS:
        ax.axvline(x, color=MUTED, linewidth=0.6, linestyle=":")
    curves, final_val = found[:2]
    if base is not None:
        mean, _ = base[0][f"val_{metric}"]
        ax.plot(np.arange(1, len(mean) + 1), mean, color=PAPER, linewidth=1.1, linestyle="--")
    for split, style in (("train", "-"), ("val", "--")):
        mean, sd = curves[f"{split}_{metric}"]
        epochs = np.arange(1, len(mean) + 1)
        ax.plot(epochs, mean, color=OURS, linestyle=style, linewidth=1.5)
        high = np.minimum(mean + sd, 1) if metric == "bacc" else mean + sd
        ax.fill_between(epochs, np.maximum(mean - sd, 0), high, color=OURS, alpha=0.15,
                        linewidth=0)
    if metric == "bacc":
        ax.scatter([len(mean)], [final_val], color=OURS, marker="D", s=20, zorder=4)


def curves_all_figure(curves_root, dataset, folds, wins, note=""):
    """Curves of the winner of every configuration in one fold or in each of `folds`
    (curve_stats), from the retrained runs in `curves_root` (scripts/retrain_curves.py).
    Top half: balanced accuracy; bottom half: loss; one row per family, one panel per
    configuration: training (solid) and validation (dashed), mean ± sd over the selection
    runs (4 seeds per fold); in gray, the validation curve of the row's base (B0, B1, CT);
    the diamond and the number in the title are the saved validation balanced accuracy of
    the final predictor (mean over the folds); a panel with fewer folds says how many.
    Returns the Figure (not saved)."""
    n_all = len(_folds(folds))
    stats = {c: curve_stats(curves_root, dataset, c, folds, wins)
             for row in CURVE_GRID for c in row if c}
    n_rows = len(CURVE_GRID)
    fig = Figure(figsize=(17, 13.5), layout="constrained")
    axes = fig.subplots(len(CURVE_METRICS) * n_rows, len(CURVE_GRID[0]), sharex=True)
    for m, (metric, label) in enumerate(CURVE_METRICS):
        block = axes[m * n_rows:(m + 1) * n_rows]
        first = block[0, 0]
        for r, row in enumerate(CURVE_GRID):
            for c, config in enumerate(row):
                ax = block[r, c]
                _style(ax)
                if ax is not first:
                    ax.sharey(first)
                if c > 0:
                    ax.tick_params(labelleft=False)
                if config is None:  # the legend goes in this slot
                    ax.set_axis_off()
                    if m == 0:
                        ax.legend(handles=[
                            Line2D([], [], color=OURS, label="training"),
                            Line2D([], [], color=OURS, linestyle="--", label="validation"),
                            Line2D([], [], color=PAPER, linestyle="--",
                                   label="validation of the\nrow's base (B0, B1, CT)"),
                            Line2D([], [], color=OURS, marker="D", linestyle="",
                                   label="final predictor (val)")],
                            loc="center", frameon=False, fontsize=9)
                    continue
                found = stats[config]
                title = config
                if found is None:
                    title += ": no winner"
                else:
                    _curve_panel(ax, metric, found, stats[row[0]] if c > 0 else None)
                    if metric == "bacc":
                        part = "" if found[3] == n_all else f", {found[3]}/{n_all} folds"
                        title += f"  (val {100 * found[1]:.1f}{part})"
                ax.set_title(title, fontsize=9.5, color=INK, pad=3)
            block[r, 0].set_ylabel(label if r == 1 else "", fontsize=10, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", fontsize=9, color=INK)
    runs = ("its 4 selection runs" if n_all == 1 else
            f"the 4 selection runs of the winner of each fold ({4 * n_all} runs)")
    fig.suptitle(f"{dataset}, {_fold_label(folds)}: winner of every configuration, mean ± sd "
                 f"over {runs}, seeds 100-103; restarts dotted{note}", fontsize=12, color=INK)
    return fig


def retrain_notes(curves_root):
    """dataset -> note for the curves figures, from retrain_check.csv: the retrained runs
    either equal the saved ones or differ (runs made on another machine)."""
    path = Path(curves_root) / "retrain_check.csv"
    if not path.exists():
        return {}
    notes = {}
    for dataset, rows in pd.read_csv(path).groupby("dataset"):
        largest = rows["max_diff_bacc"].max()
        notes[dataset] = (
            "\nretrained runs identical to the saved ones" if largest == 0 else
            "\nretrained on another machine than the runs: same protocol, not the same runs "
            f"(validation balanced accuracy up to {100 * largest:.1f} points apart)")
    return notes


def write_curves_all(curves_root, out, wins, datasets, folds):
    """curves_all_<dataset>.png/.pdf, mean over `folds`, and curves_all_folds.pdf with
    one page per (dataset, fold). Returns the PNG paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    notes = retrain_notes(curves_root)
    written = []
    with warnings.catch_warnings(), PdfPages(out / "curves_all_folds.pdf") as pages:
        warnings.simplefilter("ignore", RuntimeWarning)  # nanmean of seeds without values
        for dataset in datasets:
            note = notes.get(dataset, "")
            written.append(_save(curves_all_figure(curves_root, dataset, folds, wins, note),
                                 out / f"curves_all_{dataset}"))
            for f in folds:
                pages.savefig(curves_all_figure(curves_root, dataset, f, wins, note),
                              bbox_inches="tight")
    return written


# ------------------------------------------------------------------ all

def make_all(root, out, tables, compact_configs=None, curves_all=None):
    """Write the tables and figures of `tables` (analysis.analyze), all in <out>. The
    learning curves are the mean over the analysed folds; curves_all_folds.pdf has them
    fold by fold.

    `compact_configs`: rows of the compact table (default COMPACT_ROWS).
    `curves_all`: folder of the retrained curves (scripts/retrain_curves.py); without
    it, no curves of every configuration. Returns the PNG paths.
    """
    compact_configs = COMPACT_ROWS if compact_configs is None else compact_configs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary, comp = tables["summary"], tables["comparisons"]
    for name, table in (("main_table", main_table(summary)),
                        ("main_table_compact", main_table(summary, compact_configs,
                                                          compact=True))):
        (out / f"{name}.md").write_text(table_markdown(table, TABLE_NOTE))
        table.to_csv(out / f"{name}.csv")
    written = [plot_matrix(comp, tables["hypotheses"], out / "effects_matrix",
                           len(tables["folds"])),
               plot_cocktail(comp, out / "cocktail_loo"),
               plot_overview(comp, tables["hypotheses"], out / "overview"),
               plot_scores(summary, out / "scores")]
    for dataset in tables["datasets"]:
        try:
            written.append(plot_curves(root, dataset, tables["folds"], out / f"curves_{dataset}",
                                       tables["winners"]))
        except ValueError as error:
            warnings.warn(str(error))
    if curves_all is None or not Path(curves_all).exists():
        warnings.warn("no retrained curves (scripts/retrain_curves.py): "
                      "no curves of every configuration")
        return written
    written += write_curves_all(curves_all, out, tables["winners"], tables["datasets"],
                                tables["folds"])
    return written
