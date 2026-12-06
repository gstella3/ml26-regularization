"""Tables and figures from the analysis. Text is in English (the poster language).

Everything is built from the tables of analysis.analyze() and from the saved curves.
Figures are saved as PNG and PDF (vector, for printing). Colors: blue = ours, gray =
paper; orange is the second series in the curves (always also told apart by labels). In the
effects matrix, blue/orange mean better/worse than B0 instead.
Matplotlib's Figure is used directly, so no display is needed. Which of these files go
on the poster is the students' choice: "poster/" holds those listed in docs/proposal.md.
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
POSTER_DATASETS = ("phoneme", "cnae-9")  # learning curves on the poster (proposal)
CURVE_CONFIGS = ("B1", "CT")
RESTARTS = tr.SNAPSHOT_EPOCHS[:-1]  # end of the first two cosine cycles (epochs)
# Reference rows of the main table: the paper's Table 2 (one split).
PAPER_ROWS = {"Paper: MLP": "MLP", "Paper: XGBoost": "XGBoost",
              "Paper: MLP + cocktail (13)": "MLP+cocktail"}
# Rows of the compact table on the poster, chosen by the students before the experiments
# (docs/decisions.md, 06/12): baselines, each regularizer on B0 (as in the paper's
# Table 11), cocktail, XGBoost, then the paper's rows.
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


def curve_stats(root, dataset, config, fold, wins):
    """Mean and sd over the seeds of the winner's curves (its 4 selection runs), and
    its mean validation balanced accuracy (fraction: the final predictor of SE/SWA).
    None if the fold has no winner or no curves."""
    winner = _winner(wins, dataset, config, fold)
    if winner is None:
        return None
    key = search.frozen(winner["params"])
    rows = [r for r in res.read_curves(root, dataset, config, fold)
            if search.frozen(r["params"]) == key]
    if not rows:
        return None
    length = min(len(r[res.CURVE_KEYS[0]]) for r in rows)
    curves = {name: np.array([r[name][:length] for r in rows], dtype=float)
              for name in res.CURVE_KEYS}
    stats = {name: (np.nanmean(v, axis=0),
                    np.nanstd(v, axis=0, ddof=1) if len(v) > 1 else np.zeros(length))
             for name, v in curves.items()}
    return stats, winner["val_bacc"] / 100, len(rows)


def plot_curves(root, dataset, fold, path, wins, configs=CURVE_CONFIGS):
    """Loss and balanced accuracy per epoch of the winners, training (solid) and
    validation (dashed): mean ± sd over the 4 selection seeds; restarts dotted."""
    colors = dict(zip(configs, (OURS, ORANGE)))
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, title in zip(axes, ("weighted cross-entropy", "balanced accuracy")):
        _style(ax)
        ax.set_title(f"{dataset}, fold {fold}: {title}", fontsize=11, color=INK)
        ax.set_xlabel("epoch", fontsize=10, color=INK)
        for x in RESTARTS:
            ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=":")
    found = []
    for config in configs:
        stats = curve_stats(root, dataset, config, fold, wins)
        if stats is None:
            warnings.warn(f"no curves for {dataset}/{config}/fold{fold}")
            continue
        found.append(config)
        curves, final_val, _ = stats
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
        raise ValueError(f"no curves at all for {dataset} fold {fold}")
    handles = [Line2D([], [], color=colors[c], linewidth=2, label=c) for c in found]
    handles += [Line2D([], [], color=INK, linestyle="-", label="training"),
                Line2D([], [], color=INK, linestyle="--", label="validation"),
                Line2D([], [], color=MUTED, marker="D", linestyle="",
                       label="final predictor (val)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=10)
    return _save(fig, path)


# ------------------------------------------------------------------ all

def make_all(root, out, tables, fold=1, compact_configs=None):
    """Write the tables and figures of `tables` (analysis.analyze) under <out>.

    <out>/poster: the elements listed in docs/proposal.md; <out>/extra: the others.
    `fold`: fold of the learning curves (0-based; the proposal's "turn 1" is fold=1).
    `compact_configs`: rows of the compact table (default COMPACT_ROWS). Returns the
    PNG paths.
    """
    compact_configs = COMPACT_ROWS if compact_configs is None else compact_configs
    out = Path(out)
    poster, extra = out / "poster", out / "extra"
    poster.mkdir(parents=True, exist_ok=True)
    summary, comp = tables["summary"], tables["comparisons"]
    for name, table in (("main_table", main_table(summary)),
                        ("main_table_compact", main_table(summary, compact_configs,
                                                          compact=True))):
        (poster / f"{name}.md").write_text(table_markdown(table, TABLE_NOTE))
        table.to_csv(poster / f"{name}.csv")
    written = [plot_matrix(comp, tables["hypotheses"], poster / "effects_matrix",
                           len(tables["folds"])),
               plot_effects(comp, extra / "effects"),  # the same effects, as intervals
               plot_cocktail(comp, poster / "cocktail_loo"),
               plot_xgb(comp, extra / "xgb"),
               plot_agreement(tables["paper_comparison"], extra / "agreement"),
               plot_effects(comp, extra / "effects_vs_B1", group="vs_B1")]
    if fold not in tables["folds"]:
        warnings.warn(f"fold {fold} was not analysed: no learning curves")
        return written
    for dataset in tables["datasets"]:
        folder = poster if dataset in POSTER_DATASETS else extra
        try:
            written.append(plot_curves(root, dataset, fold, folder / f"curves_{dataset}",
                                       tables["winners"]))
        except ValueError as error:
            warnings.warn(str(error))
    return written
