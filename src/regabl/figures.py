"""Tables and figures from the analysis. Text is in English (the poster language).

Everything is built from the tables of analysis.analyze() and from the saved curves.
Figures are saved as PNG and PDF (vector, for printing). Colors: in the learning curves
gray is the baseline B0 and blue/orange the two best configurations on validation (also
told apart by labels); in the effects matrix blue/orange mean better/worse than B0.
Matplotlib's Figure is used directly, so no display is needed. make_all writes, in one
folder, the tables, the effects matrix and the learning curves (B0 and the two best
configurations on validation).
"""
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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
# learning curves of each dataset: the baseline and the best configurations on validation
CURVE_REFERENCE = "B0"
N_BEST_CURVES = 2
RESTARTS = tr.SNAPSHOT_EPOCHS[:-1]  # end of the first two cosine cycles (epochs)
# Reference rows of the main table: the paper's Table 2 (one split).
PAPER_ROWS = {"Paper: MLP": "MLP", "Paper: XGBoost": "XGBoost",
              "Paper: MLP + cocktail (13)": "MLP+cocktail"}
# Rows of the compact table on the poster, fixed before the experiments: baselines, each
# regularizer on B0 (as in the paper's Table 11), cocktail, XGBoost, then the paper's rows.
COMPACT_ROWS = ("B0", "B1", "B0+L2", "B0+DO", "B0+BN", "B0+SE", "B0+SWA", "B0+MU", "CT", "XGB",
                *PAPER_ROWS)
# Datasets of the tables and figures (columns of the tables and of the effects matrix,
# learning curves), chosen by the students after the results (docs/decisions.md, 12/12);
# every dataset stays in comparisons.csv, summary.csv and hypotheses.md.
FIGURE_DATASETS = ("mfeat-factors", "cnae-9", "adult", "bank-marketing")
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

def _row(rows, dataset, label):
    found = rows[(rows["dataset"] == dataset) & (rows["label"] == label)]
    return found.iloc[0] if len(found) else None


MATRIX_CLIP = 10  # points: the color saturates beyond +-10 (the numbers are printed)
# (group, label) of analysis.pairs(): B0+L2 (the paper's WD), B0+X, then CT - B0
MATRIX_ROWS = (("single", "WD"), *(("single", r) for r in an.SINGLE), ("cocktail", "CT vs B0"))


def _signed(value):
    """+1.3, -0.4; 0.0 without a sign when it rounds to zero."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def plot_matrix(comp, path, n_folds, datasets=None):
    """Effect of each regularizer on B0, and of the cocktail, as a matrix (rows: B0+X and
    CT; columns: datasets), like the paper's Table 11. Each cell: our effect, its 95%
    interval and the paper's effect; color = our effect (blue better than B0, orange
    worse). The outcomes of H1 and H2 are in hypotheses.md, not in the figure."""
    cmap = LinearSegmentedColormap.from_list("effect", [ORANGE, "white", OURS])
    norm = TwoSlopeNorm(vmin=-MATRIX_CLIP, vcenter=0, vmax=MATRIX_CLIP)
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
            diff = math.nan if row is None else row["diff"]
            known = not math.isnan(diff)
            color = cmap(norm(np.clip(diff, -MATRIX_CLIP, MATRIX_CLIP))) if known else "#f2f2f2"
            ax.add_patch(Rectangle((j + 0.03, y + 0.04), 0.94, 0.92, facecolor=color,
                                   edgecolor="none", linewidth=0))
            dark = known and abs(diff) > 0.7 * MATRIX_CLIP
            ink, muted = ("white", "white") if dark else (INK, MUTED)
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
             f"\nBlue: better than B0, orange: worse (color capped at ±{MATRIX_CLIP}).",
             ha="center", va="top",
             fontsize=9, color=MUTED)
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
    the number of runs and of folds used. stats["epoch"] holds the epoch numbers (from 0
    for the retrained curves, from 1 for those the runs saved). Folds without a winner or
    curves are left out; None if no fold has them."""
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
    starts = {int(r["epoch"][0]) if "epoch" in r else 1 for r in rows}
    if len(starts) > 1:
        raise ValueError(f"curves of {dataset}/{config} start at different epochs")
    first = starts.pop()
    length = min(len(r[res.CURVE_KEYS[0]]) for r in rows)
    curves = {name: np.array([r[name][:length] for r in rows], dtype=float)
              for name in res.CURVE_KEYS}
    stats = {name: (np.nanmean(v, axis=0),
                    np.nanstd(v, axis=0, ddof=1) if len(v) > 1 else np.zeros(length))
             for name, v in curves.items()}
    stats["epoch"] = (np.arange(first, first + length, dtype=float), np.zeros(length))
    return stats, float(np.mean(finals)), len(rows), len(finals)


def best_on_validation(summary, dataset, n=N_BEST_CURVES, exclude=(CURVE_REFERENCE,)):
    """The `n` MLP configurations of `dataset` with the highest validation balanced accuracy
    of their winners, mean over the analysed folds (summary 'val_bacc': selection runs,
    trained on the training set only; the test is never used). Only configurations with a
    winner in every fold; ties (to 10 decimals) go to the earlier configuration of CONFIGS.
    Returns a list of (config, val_bacc in points)."""
    rows = summary[(summary["dataset"] == dataset) & (summary["model"] == "MLP")
                   & (summary["folds_without_winner"] == 0) & summary["val_bacc"].notna()
                   & ~summary["config"].isin(exclude)]
    rows = rows.assign(key=rows["val_bacc"].round(10),
                       order=rows["config"].map(list(an.CONFIGS).index))
    rows = rows.sort_values(["key", "order"], ascending=[False, True]).head(n)
    return list(zip(rows["config"], rows["val_bacc"]))


def plot_curves(root, dataset, folds, path, wins, configs, labels=None, note=""):
    """Loss and balanced accuracy per epoch of the winners of `configs` (at most 3: gray,
    blue, orange) in one fold or in each of `folds`, training (solid) and validation
    (dashed): mean ± sd over their selection runs (4 seeds per fold); restarts dotted.
    `labels`: config -> legend text; `note`: added to the title."""
    if len(configs) > 3:
        raise ValueError("at most 3 configurations")
    labels = labels or {}
    colors = dict(zip(configs, (PAPER, OURS, ORANGE)))
    fig = Figure(figsize=(9.6, 4.4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, title in zip(axes, ("weighted cross-entropy", "balanced accuracy")):
        _style(ax)
        ax.set_title(title, fontsize=11, color=INK)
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
        label = labels.get(config, config)
        found.append((config, label if n_folds == n_all else f"{label} ({n_folds}/{n_all} folds)"))
        for ax, metric in zip(axes, ("loss", "bacc")):
            for split, style in (("train", "-"), ("val", "--")):
                mean, sd = curves[f"{split}_{metric}"]
                epochs = curves["epoch"][0]
                ax.plot(epochs, mean, color=colors[config], linestyle=style, linewidth=2)
                # the band stays within the possible values: loss >= 0, accuracy <= 1
                high = np.minimum(mean + sd, 1) if metric == "bacc" else mean + sd
                ax.fill_between(epochs, np.maximum(mean - sd, 0), high, color=colors[config],
                                alpha=0.15, linewidth=0)
            if metric == "bacc":
                ax.scatter([epochs[-1]], [final_val], color=colors[config], marker="D", s=40,
                           zorder=4)
    if not found:
        raise ValueError(f"no curves at all for {dataset}, {_fold_label(folds)}")
    handles = [Line2D([], [], color=colors[c], linewidth=2, label=label) for c, label in found]
    handles += [Line2D([], [], color=INK, linestyle="-", label="training"),
                Line2D([], [], color=INK, linestyle="--", label="validation"),
                Line2D([], [], color=MUTED, marker="D", linestyle="",
                       label="final predictor (val)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"{dataset}, {_fold_label(folds)}: winners, mean ± sd over their selection "
                 f"runs (seeds 100-103); restarts dotted{note}", fontsize=11, color=INK)
    return _save(fig, path)


def write_curves(curves_root, out, tables, datasets=None):
    """curves_<dataset>: the baseline CURVE_REFERENCE and the N_BEST_CURVES configurations
    with the highest validation balanced accuracy (best_on_validation), from the retrained
    curves of every configuration in `curves_root` (scripts/retrain_curves.py), for
    `datasets` (default: every analysed dataset). Returns the PNG paths."""
    notes = retrain_notes(curves_root)
    written = []
    for dataset in tables["datasets"] if datasets is None else datasets:
        best = best_on_validation(tables["summary"], dataset)
        labels = {CURVE_REFERENCE: f"{CURVE_REFERENCE} (baseline)"}
        for rank, (config, val) in enumerate(best, 1):
            place = "best" if rank == 1 else f"no. {rank}"
            labels[config] = f"{config} ({place} on val, {val:.1f})"
        try:
            written.append(plot_curves(curves_root, dataset, tables["folds"],
                                       Path(out) / f"curves_{dataset}", tables["winners"],
                                       (CURVE_REFERENCE, *(c for c, _ in best)), labels,
                                       notes.get(dataset, "")))
        except ValueError as error:
            warnings.warn(str(error))
    return written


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


# ------------------------------------------------------------------ all

def make_all(out, tables, compact_configs=None, curves_all=None, datasets=None):
    """Write, all in <out>, the tables of `tables` (analysis.analyze), the effects matrix
    (points gained over B0 by each regularizer and by the cocktail) and the learning curves
    of each dataset (write_curves: B0 and the two best configurations on validation, mean
    over the analysed folds).

    `compact_configs`: rows of the compact table (default COMPACT_ROWS).
    `datasets`: the datasets of every table and figure, in order (default FIGURE_DATASETS);
    those not analysed are left out, and if none is analysed every analysed dataset.
    `curves_all`: folder of the retrained curves (scripts/retrain_curves.py); without
    it, no learning curves. Returns the PNG paths.
    """
    compact_configs = COMPACT_ROWS if compact_configs is None else compact_configs
    datasets = FIGURE_DATASETS if datasets is None else datasets
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    comp = tables["comparisons"]
    shown = [d for d in datasets if d in set(tables["datasets"])] or list(tables["datasets"])
    summary = tables["summary"][tables["summary"]["dataset"].isin(shown)]
    for name, table in (("main_table", main_table(summary)),
                        ("main_table_compact", main_table(summary, compact_configs,
                                                          compact=True))):
        (out / f"{name}.md").write_text(table_markdown(table, TABLE_NOTE), encoding="utf-8")
        table.to_csv(out / f"{name}.csv")
    written = [plot_matrix(comp, out / "effects_matrix", len(tables["folds"]), shown)]
    if curves_all is None or not Path(curves_all).exists():
        warnings.warn("no retrained curves (scripts/retrain_curves.py): no learning curves")
        return written
    return written + write_curves(curves_all, out, tables, shown)
