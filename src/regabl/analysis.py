"""Analysis of the results: checks, summaries, comparisons, hypotheses (docs/analysis.md).

All metrics and differences are in POINTS of balanced accuracy (percent). The rules were
fixed before the experiments (docs/decisions.md): margin of +-1 point, 95% interval of
Nadeau and Bengio on the per-fold differences, a verdict only for H1 and H2. Winners
are chosen with the rule of the runs (search.select_winner, xgb.select_winner), so the
analysis and the final runs always agree; the test set never enters a choice.
Values written to the outputs are in English, as the poster.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from regabl import experiments as exp
from regabl import paper
from regabl import results as res
from regabl import search
from regabl import xgb
from regabl.data import DATASETS, N_FOLDS

MARGIN = 1.0              # points: negligible / relevant threshold (docs/decisions.md)
N_TEST_OVER_TRAIN = 0.25  # Nadeau-Bengio correction: test 20%, training + validation 80%
MIN_FOLDS = 2             # with fewer paired folds there is no interval: "not evaluable"
BOUNDARY_MIN_VALUES = 3   # grid boundary counted only for parameters with >= 3 values
SINGLE = tuple(exp.REGULARIZERS)
INTEGER_PARAMS = {name for grid in (exp.GRID, xgb.GRID) for name, values in grid.items()
                  if all(isinstance(v, int) for v in values)}
XGB = xgb.CONFIG
CONFIGS = (*exp.CONFIGS, XGB)
# Hypotheses (docs/proposal.md): the three effects of H1 and the expected outcome of H2.
H1_EFFECTS = (("mfeat-factors", "SWA"), ("cnae-9", "SWA"), ("cnae-9", "MU"))
H2_EXPECTED = {"cnae-9": "relevant and positive"}


# ---------------------------------------------------------------- models

def is_xgb(config):
    return config == XGB


def model_of(config):
    return "XGB" if is_xgb(config) else "MLP"


def config_grid(config, dataset):
    """Combinations searched for `config` on `dataset`, in the order of its grid."""
    return xgb.grid() if is_xgb(config) else exp.grid(config, dataset)


def final_seeds(config):
    return (xgb.PHASE_SEEDS["final"],) if is_xgb(config) else exp.PHASE_SEEDS["final"]


def search_seed(config):
    return xgb.PHASE_SEEDS["search"] if is_xgb(config) else search.SEARCH_SEED


def select_winner(rows, config):
    """The rule of the runs: the analysis gets the winner that the final runs used."""
    return xgb.select_winner(rows) if is_xgb(config) else search.select_winner(rows, config)


def training_family(config):
    """Configurations of one family share their trainings (SE and SWA change the predictor)."""
    return XGB if is_xgb(config) else search.training_regs(config)


def varying_params(config, dataset):
    """Parameters with more than one value in the grid of `config` on `dataset`.

    Returns {name: sorted values}.
    """
    values = {}
    for params in config_grid(config, dataset):
        for name, value in params.items():
            if value is not None:
                values.setdefault(name, set()).add(value)
    return {name: sorted(found) for name, found in values.items() if len(found) > 1}


def pairs():
    """The 22 comparisons of a dataset, (group, a, b, label): the difference is a - b."""
    out = [("baseline", "B1", "B0", "B1 vs B0")]
    out.append(("single", "B0+L2", "B0", "WD"))  # the paper's WD column: decay always on
    out += [("single", f"B0+{r}", "B0", r) for r in SINGLE]
    out += [("vs_B1", f"B1+{r}", "B1", r) for r in SINGLE]
    out += [("cocktail", "CT", "B0", "CT vs B0"), ("cocktail", "CT", "B1", "CT vs B1")]
    out += [("loo", f"CT-{r}", "CT", r) for r in SINGLE]  # negative: r was helping
    out.append(("loo", "CT-L2", "CT", "L2"))
    out += [("xgb", "CT", XGB, "CT vs XGB"), ("xgb", "B1", XGB, "B1 vs XGB")]
    return out


def hypothesis_of(dataset, group, label):
    """'H1' or 'H2' for the 4 comparisons with a verdict, '' for the exploratory ones."""
    if group == "single" and (dataset, label) in H1_EFFECTS:
        return "H1"
    if group == "cocktail" and label == "CT vs B0" and dataset in H2_EXPECTED:
        return "H2"
    return ""


# ---------------------------------------------------------------- checks

def _diverged(row):
    if row["phase"] == "final":
        return row["test"]["bacc"] is None or row["test"]["loss"] is None
    return not search.is_valid(row)


def fold_report(root, dataset, config, fold):
    """State of one (dataset, configuration, fold), checked against the protocol.

    Returns a dict with: problems (runs missing or inconsistent: the analysis stops),
    winner (parameters, or None if the protocol gave no winner), selection (the runs
    that chose the winner), final (the final rows), diverged (runs per phase) and rows
    (every row read, for the checks on versions).
    """
    where = f"{dataset}/{config}/fold{fold}"
    rows = res.load_selection_rows(root, dataset, config, fold)
    final = [r for r in res.read_records(res.result_path(root, dataset, config, fold))
             if r["phase"] == "final"]
    report = {"dataset": dataset, "config": config, "fold": fold, "problems": [],
              "winner": None, "selection": [], "final": final, "rows": rows + final,
              "diverged": {phase: sum(_diverged(r) for r in rows + final if r["phase"] == phase)
                           for phase in ("search", "rerun", "final")}}
    allowed = {search.frozen(p) for p in config_grid(config, dataset)}
    if any(search.frozen(r["params"]) not in allowed for r in rows + final):
        report["problems"].append(f"{where}: runs outside the current grid (the design "
                                  "changed after these runs)")
        return report
    missing = allowed - {search.frozen(r["params"]) for r in rows if r["phase"] == "search"}
    if missing:
        report["problems"].append(f"{where}: {len(missing)} of {len(allowed)} search runs "
                                  "missing")
        return report
    try:
        winner = select_winner(rows, config)
    except ValueError as error:  # a rerun of one of the best combinations is missing
        report["problems"].append(f"{where}: {error}")
        return report
    if winner is None:  # every valid choice diverged: reported, not a problem
        if final:
            report["problems"].append(f"{where}: final runs without a winner")
        return report
    key = search.frozen(winner)
    report["winner"] = winner
    report["selection"] = [r for r in rows if search.frozen(r["params"]) == key]
    lacking = sorted(set(final_seeds(config)) - {r["seed"] for r in final})
    if lacking:
        report["problems"].append(f"{where}: final seeds {lacking} missing")
    if any(search.frozen(r["params"]) != key for r in final):
        report["problems"].append(f"{where}: final runs with parameters other than the "
                                  "winner's")
    return report


def check_completeness(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """Check every (dataset, configuration, fold). Returns {problems, warnings, folds}.

    A run that should exist and does not is a problem. Diverged runs and folds
    without a winner follow the protocol: they are counted, not problems.
    """
    reports = [fold_report(root, d, c, f) for d in datasets for c in CONFIGS for f in folds]
    problems = [p for r in reports for p in r["problems"]]
    rows = [row for r in reports for row in r["rows"]]
    warnings = []
    marker = Path(root) / search.ROOT_MARKER
    if marker.exists() and marker.read_text().split()[:1] == ["fake"]:
        warnings.append("fake results (pilot on random data): not results of the project")
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], set()).add(row["commit"])
    commits = sorted(set().union(*by_dataset.values()))
    if len(commits) > 1:
        each = "; ".join(f"{d}: {', '.join(sorted(c))}" for d, c in by_dataset.items())
        warnings.append(f"runs from {len(commits)} code versions ({each})")
    if any(c.endswith("-dirty") for c in commits):
        warnings.append("some runs come from uncommitted code")
    for library in ("torch", "xgboost"):
        versions = sorted({row[library] for row in rows if library in row})
        if len(versions) > 1:
            warnings.append(f"runs from {library} {versions}: computing times are comparable "
                            "only between runs of the same machine")
    return {"problems": problems, "warnings": warnings, "folds": reports}


def require_complete(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """check_completeness, raising ValueError with the list of problems if any."""
    report = check_completeness(root, datasets, folds)
    if report["problems"]:
        shown = "\n".join(report["problems"][:20])
        more = len(report["problems"]) - 20
        raise ValueError(f"{len(report['problems'])} problems in the results:\n{shown}"
                         + (f"\n... and {more} more" if more > 0 else ""))
    return report


# ------------------------------------------------------------- summaries

def _mean(values):
    values = [math.nan if v is None else v for v in values]
    return float(np.mean(values)) if values else math.nan


def winners(reports):
    """One row per (dataset, configuration, fold): the winner and its selection runs.

    Training and validation balanced accuracy (points) and loss are means over the runs
    that chose the winner: seeds 100-103 for the MLP, the search run for XGBoost
    (deterministic). `winner` is False if the protocol gave no winner; `params` keeps
    the parameters as a dict (not written to the CSV files).
    """
    flat = []
    for r in reports:
        row = {"dataset": r["dataset"], "config": r["config"], "model": model_of(r["config"]),
               "fold": r["fold"], "winner": r["winner"] is not None, "params": r["winner"],
               "n_selection_runs": len(r["selection"])}
        for split in ("train", "val"):
            runs = r["selection"]
            row[f"{split}_bacc"] = 100 * _mean([x[split]["bacc"] for x in runs])
            row[f"{split}_loss"] = _mean([x[split]["loss"] for x in runs])
        row.update(r["winner"] or {})
        flat.append(row)
    table = pd.DataFrame(flat)
    for name in INTEGER_PARAMS & set(table):
        table[name] = table[name].astype("Int64")  # 64, not 64.0 (NaN in the other model)
    return table


def load_table(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """results.load_all restricted to the datasets, folds and configurations analysed."""
    table = res.load_all(root)
    table = table[table["dataset"].isin(datasets) & table["fold"].isin(list(folds))
                  & table["config"].isin(CONFIGS)].copy()
    for column in [c for c in table if c.endswith(("_bacc", "_loss"))] + ["seconds"]:
        table[column] = pd.to_numeric(table[column])
    return table


def fold_values(table, dataset, config):
    """Test balanced accuracy (points) per fold, mean over the final seeds that did not
    diverge. A fold without a winner, or whose final runs all diverged, is absent."""
    rows = table[(table["dataset"] == dataset) & (table["config"] == config)
                 & (table["phase"] == "final")]
    return (rows.groupby("fold")["test_bacc"].mean() * 100).dropna()


def summarize(table, wins, datasets=DATASETS, folds=range(N_FOLDS)):
    """Results of each (dataset, configuration), in points.

    Test: final runs (mean over seeds in each fold, then mean and sd between folds; sd
    between seeds as the mean over folds). Training and validation: the winners'
    selection runs, trained on the training set only. Errors are 100 - accuracy.
    """
    out = []
    for dataset in datasets:
        for config in CONFIGS:
            final = table[(table["dataset"] == dataset) & (table["config"] == config)
                          & (table["phase"] == "final")]
            values = fold_values(table, dataset, config)
            cell = wins[(wins["dataset"] == dataset) & (wins["config"] == config)]
            won = cell[cell["winner"]]
            item = {"dataset": dataset, "config": config, "model": model_of(config),
                    "n_folds": len(values), "n_folds_expected": len(folds),
                    "folds_without_winner": int((~cell["winner"]).sum()),
                    "final_diverged": int(final["test_bacc"].isna().sum()),
                    "test_bacc": values.mean(), "test_sd_folds": values.std(ddof=1),
                    "test_sd_seeds": (final["test_bacc"] * 100).groupby(final["fold"])
                    .std(ddof=1).mean()}
            for split in ("train", "val"):
                item[f"{split}_bacc"] = won[f"{split}_bacc"].mean()
                item[f"{split}_sd_folds"] = won[f"{split}_bacc"].std(ddof=1)
            for split in ("train", "val", "test"):
                item[f"{split}_err"] = 100 - item[f"{split}_bacc"]
            out.append(item)
    return pd.DataFrame(out)


# ----------------------------------------------------------- comparisons

def nadeau_bengio(diffs, ratio=N_TEST_OVER_TRAIN):
    """Mean, standard error and 95% interval of per-fold differences.

    se = sqrt((1/n + ratio) * var(d, ddof=1)); interval = mean +- t(0.975, n-1) * se.
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < MIN_FOLDS:
        raise ValueError(f"need at least {MIN_FOLDS} differences")
    mean = d.mean()
    se = math.sqrt((1 / n + ratio) * d.var(ddof=1))
    half = stats.t.ppf(0.975, n - 1) * se
    return mean, se, mean - half, mean + half


def verdict(lo, hi, margin=MARGIN):
    """negligible: interval inside +-margin; relevant: fully outside on one side.

    None without an interval (fewer than MIN_FOLDS paired folds).
    """
    if lo is None or hi is None or math.isnan(lo) or math.isnan(hi):
        return None
    if lo >= -margin and hi <= margin:
        return "negligible"
    if lo > margin or hi < -margin:
        return "relevant"
    return "inconclusive"


def compare_all(table, datasets=DATASETS):
    """Difference (a - b), standard error and 95% interval of every pair and dataset.

    Only paired folds are used: those where both configurations have a test value.
    No verdict here: it is given only for H1 and H2 (hypotheses()).
    """
    out = []
    for dataset in datasets:
        values = {config: fold_values(table, dataset, config) for config in CONFIGS}
        for group, a, b, label in pairs():
            common = values[a].index.intersection(values[b].index)
            diffs = values[a][common] - values[b][common]
            row = {"dataset": dataset, "group": group, "a": a, "b": b, "label": label,
                   "hypothesis": hypothesis_of(dataset, group, label),
                   "n_folds": len(common), "diff": diffs.mean() if len(common) else math.nan,
                   "se": math.nan, "lo": math.nan, "hi": math.nan}
            if len(common) >= MIN_FOLDS:
                row["diff"], row["se"], row["lo"], row["hi"] = nadeau_bengio(diffs)
            out.append(row)
    return pd.DataFrame(out)


def paper_comparison(comp):
    """Our single-regularizer effects against Table 11: sign and size.

    Size compatible if |ours - paper| <= 2 * sqrt(se_ours^2 + se_paper^2), with se_ours
    the Nadeau-Bengio standard error and se_paper our approximation of the paper's.
    """
    out = []
    for _, row in comp[comp["group"] == "single"].iterrows():
        effect = paper.TABLE11_EFFECTS[row["dataset"]][row["label"]]
        threshold = 2 * math.hypot(row["se"], paper.SE_DIFFERENCE[row["dataset"]])
        known = not math.isnan(threshold)
        out.append({
            "dataset": row["dataset"], "label": row["label"], "n_folds": row["n_folds"],
            "ours": row["diff"], "paper": effect,
            "same_sign": None if effect == 0 or math.isnan(row["diff"])
            else bool(np.sign(row["diff"]) == np.sign(effect)),
            "gap": abs(row["diff"] - effect), "threshold": threshold,
            "compatible": bool(abs(row["diff"] - effect) <= threshold) if known else None,
        })
    return pd.DataFrame(out)


# ------------------------------------------------------------ hypotheses

def _find(comp, dataset, group, label):
    rows = comp[(comp["dataset"] == dataset) & (comp["group"] == group)
                & (comp["label"] == label)]
    return rows.iloc[0] if len(rows) else None


def h1_outcome(found, paper_effect):
    """confirmed: relevant with the paper's sign; refuted: negligible or relevant with
    the opposite sign; otherwise inconclusive."""
    if found is None:
        return "not evaluable"
    kind, positive = found
    if kind == "relevant":
        return "confirmed" if positive == (paper_effect > 0) else "refuted"
    return "refuted" if kind == "negligible" else "inconclusive"


def h2_outcome(found, expected):
    """Expected "relevant and positive": confirmed if relevant and positive, refuted if
    negligible or relevant and negative. Expected "negligible": confirmed if negligible,
    refuted if relevant. Else inconclusive."""
    if found is None:
        return "not evaluable"
    kind, positive = found
    if expected == "negligible":
        return {"negligible": "confirmed", "relevant": "refuted"}.get(kind, "inconclusive")
    if kind == "relevant":
        return "confirmed" if positive else "refuted"
    return "refuted" if kind == "negligible" else "inconclusive"


def hypotheses(comp):
    """Outcome of each of the 4 comparisons of H1 and H2 (rules of docs/proposal.md)."""
    cells = [("H1", d, "single", label, f"B0+{label} - B0", paper.TABLE11_EFFECTS[d][label])
             for d, label in H1_EFFECTS]
    cells += [("H2", d, "cocktail", "CT vs B0", "CT - B0", paper.TABLE11_EFFECTS[d]["COCKTAIL"])
              for d in H2_EXPECTED]
    out = []
    for name, dataset, group, label, comparison, effect in cells:
        row = _find(comp, dataset, group, label)
        item = {"hypothesis": name, "dataset": dataset, "comparison": comparison,
                "paper": effect, "diff": math.nan, "lo": math.nan, "hi": math.nan,
                "n_folds": 0, "verdict": None}
        found = None
        if row is not None:
            item.update(diff=row["diff"], lo=row["lo"], hi=row["hi"], n_folds=row["n_folds"],
                        verdict=verdict(row["lo"], row["hi"]))
            if item["verdict"] is not None:
                found = (item["verdict"], bool(row["lo"] > 0))
        item["outcome"] = (h1_outcome(found, effect) if name == "H1"
                           else h2_outcome(found, H2_EXPECTED[dataset]))
        out.append(item)
    return pd.DataFrame(out)


def format_hypotheses(hyp):
    """The table of hypotheses() as Markdown (English, as the poster)."""
    def number(value, sign=True):
        return "" if math.isnan(value) else f"{value:+.2f}" if sign else f"{value:.2f}"

    lines = [f"# Hypotheses (margin ±{MARGIN:g} point, 95% interval of Nadeau and Bengio)",
             "", "| hypothesis | dataset | comparison | paper | ours | 95% interval | folds "
             "| verdict | outcome |", "|" + " --- |" * 9]
    for _, r in hyp.iterrows():
        interval = "" if math.isnan(r["lo"]) else f"[{number(r['lo'])}, {number(r['hi'])}]"
        lines.append(f"| {r['hypothesis']} | {r['dataset']} | {r['comparison']} | "
                     f"{number(r['paper'])} | {number(r['diff'])} | {interval} | "
                     f"{r['n_folds']} | {r['verdict'] or ''} | {r['outcome']} |")
    lines += ["", "H1: confirmed if relevant with the sign of the paper; refuted if negligible "
              "or relevant with the opposite sign.",
              "H2: confirmed if relevant and positive; refuted if negligible or relevant and "
              "negative."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------ model selection

def _scopes(frame):
    """(dataset, rows) for each dataset of `frame`, then ('all', every row)."""
    for dataset in [d for d in DATASETS if d in set(frame["dataset"])]:
        yield dataset, frame[frame["dataset"] == dataset]
    yield "all", frame


def _column(frame, name):
    """A parameter column; empty if no winner of `frame` has that parameter."""
    return frame[name] if name in frame else pd.Series(dtype=float)


def _scope_values(config, scope, datasets):
    """Varying parameters of `config` in a scope: the grid of its dataset, or for 'all'
    the union of the grids of `datasets`. Returns {name: sorted values}."""
    found = {}
    for dataset in datasets if scope == "all" else [scope]:
        for name, values in varying_params(config, dataset).items():
            found.setdefault(name, set()).update(values)
    return {name: sorted(values) for name, values in found.items()}


def chosen_values(wins):
    """How often each value of the grid is chosen, per configuration and dataset.

    The scope 'all' lists the values of the grids of every dataset (they can differ).
    """
    out = []
    won = wins[wins["winner"]]
    datasets = [d for d in DATASETS if d in set(won["dataset"])]
    for config in CONFIGS:
        rows = won[won["config"] == config]
        scopes = [(scope, part, _scope_values(config, scope, datasets))
                  for scope, part in _scopes(rows)]
        names = dict.fromkeys(name for *_, values in scopes for name in values)
        for name in names:
            for scope, part, values in scopes:
                column = _column(part, name)
                for value in values.get(name, ()):
                    out.append({"dataset": scope, "config": config, "parameter": name,
                                "value": value, "count": int((column == value).sum()),
                                "n_winners": len(part)})
    return pd.DataFrame(out)


def grid_boundary(wins):
    """How often the winner is at the lowest or highest value of the grid of its dataset.

    Only for parameters with at least BOUNDARY_MIN_VALUES values in that grid: with two
    values every choice is on the boundary. The scope 'all' adds up the datasets; its
    low and high are given only if they are the same in every dataset.
    """
    out = []
    won = wins[wins["winner"]]
    for config in CONFIGS:
        rows = won[won["config"] == config]
        parts = [(scope, part) for scope, part in _scopes(rows) if scope != "all"]
        grids = {scope: varying_params(config, scope) for scope, _ in parts}
        names = dict.fromkeys(name for values in grids.values() for name in values)
        for name in names:
            found = []
            for scope, part in parts:
                values = grids[scope].get(name, [])
                if len(values) < BOUNDARY_MIN_VALUES:
                    continue
                column = _column(part, name)
                found.append({"dataset": scope, "config": config, "parameter": name,
                              "low": values[0], "high": values[-1],
                              "at_low": int((column == values[0]).sum()),
                              "at_high": int((column == values[-1]).sum()),
                              "n_winners": len(part)})
            if not found:
                continue
            lows, highs = {r["low"] for r in found}, {r["high"] for r in found}
            out += found + [{
                "dataset": "all", "config": config, "parameter": name,
                "low": lows.pop() if len(lows) == 1 else math.nan,
                "high": highs.pop() if len(highs) == 1 else math.nan,
                **{key: sum(r[key] for r in found) for key in ("at_low", "at_high",
                                                                "n_winners")}}]
    return pd.DataFrame(out)


def divergence(reports):
    """Diverged runs per phase and folds without a test value, per configuration."""
    flat = pd.DataFrame([{
        "dataset": r["dataset"], "config": r["config"],
        **{f"diverged_{phase}": n for phase, n in r["diverged"].items()},
        "no_winner": r["winner"] is None,
        "no_test": r["winner"] is None or all(_diverged(x) for x in r["final"]),
    } for r in reports])
    out = flat.groupby(["dataset", "config"], sort=False).agg(
        diverged_search=("diverged_search", "sum"), diverged_rerun=("diverged_rerun", "sum"),
        diverged_final=("diverged_final", "sum"), folds_without_winner=("no_winner", "sum"),
        folds_without_test=("no_test", "sum"), folds=("no_winner", "size"))
    return out.reset_index()


# ------------------------------------------------------------------ times

def _raw_rows(root, datasets, folds):
    """Every row stored for the datasets and folds, once (as written by the runs)."""
    for dataset in datasets:
        for config in CONFIGS:
            for fold in folds:
                yield from res.read_records(res.result_path(root, dataset, config, fold))


def _training_key(dataset, fold, phase, seed, config, params):
    """Rows with the same key come from one training: only the first has its seconds."""
    return (dataset, fold, phase, seed, training_family(config), search.frozen(params))


def times_per_training(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """Mean duration (seconds) of one search training, per dataset and configuration.

    A row that shares its training with another configuration has seconds 0: it gets
    the duration written on the other row. SE and SWA share the training of the
    configuration without them, so their extra cost is not measured on its own.
    """
    duration = {}
    for row in _raw_rows(root, datasets, folds):
        key = _training_key(row["dataset"], row["fold"], row["phase"], row["seed"],
                            row["config"], row["params"])
        duration[key] = max(duration.get(key, 0.0), row["seconds"])
    out = []
    for dataset in datasets:
        for config in CONFIGS:
            seed = search_seed(config)
            measured = [duration.get(_training_key(dataset, fold, "search", seed, config,
                                                   params), 0.0)
                        for fold in folds for params in config_grid(config, dataset)]
            measured = [s for s in measured if s > 0]
            out.append({"dataset": dataset, "config": config, "model": model_of(config),
                        "seconds_mean": float(np.mean(measured)) if measured else math.nan,
                        "trainings": len(measured)})
    return pd.DataFrame(out)


def times_total(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """Computing time per dataset, model and phase, with the library versions.

    Each training is counted once (rows that share it have seconds 0). Times are
    comparable only between runs of the same machine: the versions help to tell.
    """
    flat = pd.DataFrame([{
        "dataset": row["dataset"], "model": model_of(row["config"]), "phase": row["phase"],
        "seconds": row["seconds"], "trained": row["seconds"] > 0,
        "version": row.get("xgboost") if is_xgb(row["config"]) else row.get("torch"),
    } for row in _raw_rows(root, datasets, folds)])
    if flat.empty:
        return pd.DataFrame(columns=["dataset", "model", "phase", "seconds", "hours",
                                     "trainings", "versions"])

    def total(frame, keys):
        out = frame.groupby(keys, sort=False).agg(
            seconds=("seconds", "sum"), trainings=("trained", "sum"),
            versions=("version", lambda v: ", ".join(sorted({str(x) for x in v}))))
        return out.reset_index()

    parts = [total(flat, ["dataset", "model", "phase"]),
             total(flat, ["model"]).assign(dataset="all", phase="all")]
    out = pd.concat(parts, ignore_index=True)
    out["hours"] = out["seconds"] / 3600
    return out[["dataset", "model", "phase", "seconds", "hours", "trainings", "versions"]]


# ------------------------------------------------------------------- all

def analyze(root, datasets=DATASETS, folds=range(N_FOLDS)):
    """Every table of the analysis, as a dict. Raises ValueError if runs are missing."""
    datasets, folds = tuple(datasets), tuple(folds)
    report = require_complete(root, datasets, folds)
    table = load_table(root, datasets, folds)
    wins = winners(report["folds"])
    comp = compare_all(table, datasets)
    return {
        "warnings": report["warnings"],
        "datasets": datasets,
        "folds": folds,
        "results": table,
        "winners": wins,
        "summary": summarize(table, wins, datasets, folds),
        "comparisons": comp,
        "hypotheses": hypotheses(comp),
        "paper_comparison": paper_comparison(comp),
        "chosen_values": chosen_values(wins),
        "grid_boundary": grid_boundary(wins),
        "divergence": divergence(report["folds"]),
        "times_per_training": times_per_training(root, datasets, folds),
        "times_total": times_total(root, datasets, folds),
    }
