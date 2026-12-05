"""Analysis of the results: checks, summaries, comparisons and hypotheses.

All differences and metrics are in POINTS of balanced accuracy (percent).
Rules fixed before the experiments (see docs/decisions.md): margin of +-2 points
and the Nadeau-Bengio interval below. The functions here read results through
results.py and never choose anything with the test set.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

from regabl import experiments as exp
from regabl import paper
from regabl import results as res
from regabl import selection as sel
from regabl.data import DATASETS, N_FOLDS

MARGIN = 2.0                 # points: negligible / relevant threshold
N_TEST_OVER_TRAIN = 0.25     # Nadeau-Bengio correction (20% test, 80% train)
FINAL_SEEDS = exp.PHASE_SEEDS["final"]
SELECTION_SEEDS = exp.PHASE_SEEDS["search"] + exp.PHASE_SEEDS["rerun"]
SINGLE = tuple(exp.REGULARIZERS)
PAPER_LABELS = ("WD",) + SINGLE


def pairs():
    """Comparisons (group, a, b, label): the difference is a minus b."""
    out = [("single", "B1", "B0", "WD")]
    out += [("single", f"B0+{r}", "B0", r) for r in SINGLE]
    out += [("vs_B1", f"B1+{r}", "B1", r) for r in SINGLE]
    out += [("cocktail", "CT", "B0", "CT vs B0"), ("cocktail", "CT", "B1", "CT vs B1")]
    # leave-one-out: removing X from the cocktail (negative = X was helping)
    out += [("loo", f"CT-{r}", "CT", r) for r in SINGLE]
    out.append(("loo", "CT-L2", "CT", "L2"))
    return out


# ---------------------------------------------------------------- checks

def check_completeness(root, datasets=DATASETS, configs=None, folds=range(N_FOLDS)):
    """Look for missing or inconsistent runs. Returns {"problems", "warnings"}."""
    configs = tuple(exp.CONFIGS) if configs is None else tuple(configs)
    problems, warnings, commits = [], [], set()
    for dataset in datasets:
        for config in configs:
            for fold in folds:
                where = f"{dataset}/{config}/fold{fold}"
                rows = res.read_records(res.result_path(root, dataset, config, fold))
                commits |= {r["commit"] for r in rows}
                final = [r for r in rows if r["phase"] == "final"]
                missing = set(FINAL_SEEDS) - {r["seed"] for r in final}
                if missing:
                    problems.append(f"{where}: missing final seeds {sorted(missing)}")
                selection_rows = res.load_selection_rows(root, dataset, config, fold)
                try:
                    best = sel.winner(selection_rows)
                except ValueError:
                    problems.append(f"{where}: no combination with rerun runs")
                    continue
                seeds = {r["seed"] for r in selection_rows
                         if sel.params_key(r["params"]) == best["key"]}
                if set(SELECTION_SEEDS) - seeds:
                    problems.append(f"{where}: winner lacks selection seeds "
                                    f"{sorted(set(SELECTION_SEEDS) - seeds)}")
                if any(sel.params_key(r["params"]) != best["key"] for r in final):
                    problems.append(f"{where}: final runs do not use the winning parameters")
    if len(commits) > 1:
        warnings.append(f"runs come from {len(commits)} code versions: {sorted(commits)}")
    if any(c.endswith("-dirty") for c in commits):
        warnings.append("some runs were made with uncommitted changes")
    return {"problems": problems, "warnings": warnings}


def require_complete(root, **kwargs):
    report = check_completeness(root, **kwargs)
    if report["problems"]:
        shown = "\n".join(report["problems"][:20])
        raise ValueError(f"{len(report['problems'])} problems in the results:\n{shown}")
    return report["warnings"]


# ------------------------------------------------------------- summaries

def winners(root, datasets=DATASETS, configs=None, folds=range(N_FOLDS)):
    """Winning combination of every (dataset, config, fold), as a table."""
    configs = tuple(exp.CONFIGS) if configs is None else tuple(configs)
    flat = []
    for dataset in datasets:
        for config in configs:
            for fold in folds:
                best = sel.winner(res.load_selection_rows(root, dataset, config, fold))
                row = {"dataset": dataset, "config": config, "fold": fold,
                       **best["params"]}
                row.update({k: best[k] for k in
                            ("val_bacc", "val_loss", "train_bacc", "train_loss", "n_runs")})
                for metric in ("val_bacc", "train_bacc"):
                    row[metric] *= 100
                flat.append(row)
    return pd.DataFrame(flat)


def fold_means(table, dataset, config):
    """Test balanced accuracy (points) per fold, averaged over the final seeds."""
    rows = table[(table["dataset"] == dataset) & (table["config"] == config)
                 & (table["phase"] == "final")].copy()
    rows["test_bacc"] = pd.to_numeric(rows["test_bacc"])
    grouped = rows.groupby("fold")["test_bacc"].agg(["mean", "count"])
    if list(grouped.index) != list(range(N_FOLDS)) or (grouped["count"] != len(FINAL_SEEDS)).any():
        raise ValueError(f"{dataset}/{config}: incomplete final runs")
    return grouped["mean"] * 100


def summarize(table, wins, datasets=DATASETS, configs=None):
    """Test results from final runs; train and validation from the winning runs."""
    configs = tuple(exp.CONFIGS) if configs is None else tuple(configs)
    out = []
    for dataset in datasets:
        for config in configs:
            means = fold_means(table, dataset, config)
            rows = table[(table["dataset"] == dataset) & (table["config"] == config)
                         & (table["phase"] == "final")].copy()
            rows["test_bacc"] = pd.to_numeric(rows["test_bacc"]) * 100
            seed_sd = rows.groupby("fold")["test_bacc"].std(ddof=1).mean()
            won = wins[(wins["dataset"] == dataset) & (wins["config"] == config)]
            out.append({
                "dataset": dataset, "config": config,
                "test_bacc": means.mean(), "test_err": 100 - means.mean(),
                "test_sd_folds": means.std(ddof=1), "test_sd_seeds": seed_sd,
                "train_bacc": won["train_bacc"].mean(), "train_sd_folds": won["train_bacc"].std(ddof=1),
                "val_bacc": won["val_bacc"].mean(), "val_sd_folds": won["val_bacc"].std(ddof=1),
            })
    return pd.DataFrame(out)


# ----------------------------------------------------------- comparisons

def nadeau_bengio(diffs, ratio=N_TEST_OVER_TRAIN):
    """Mean, standard error and 95% interval of per-fold differences.

    se = sqrt((1/n + ratio) * var(d, ddof=1)); interval = mean +- t(0.975, n-1) * se.
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least two differences")
    mean = d.mean()
    se = math.sqrt((1 / n + ratio) * d.var(ddof=1))
    half = stats.t.ppf(0.975, n - 1) * se
    return mean, se, mean - half, mean + half


def verdict(lo, hi, margin=MARGIN):
    """negligible: interval inside +-margin; relevant: fully outside on one side."""
    if lo >= -margin and hi <= margin:
        return "trascurabile"
    if lo > margin or hi < -margin:
        return "rilevante"
    return "inconcludente"


def compare_all(table, datasets=DATASETS, pairs_=None):
    """Difference, interval and verdict for every pair and dataset."""
    out = []
    for dataset in datasets:
        for group, a, b, label in (pairs() if pairs_ is None else pairs_):
            diffs = fold_means(table, dataset, a) - fold_means(table, dataset, b)
            mean, se, lo, hi = nadeau_bengio(diffs)
            out.append({"dataset": dataset, "group": group, "a": a, "b": b,
                        "label": label, "diff": mean, "se": se, "lo": lo, "hi": hi,
                        "verdict": verdict(lo, hi)})
    return pd.DataFrame(out)


def paper_comparison(comp):
    """Compare our single-regularizer effects with the paper's Table 11."""
    out = []
    single = comp[comp["group"] == "single"]
    for _, row in single.iterrows():
        effect = paper.TABLE11_EFFECTS[row["dataset"]][row["label"]]
        se_us = (row["hi"] - row["lo"]) / 2 / stats.t.ppf(0.975, N_FOLDS - 1)
        se_paper = paper.SE_DIFFERENCE[row["dataset"]]
        threshold = 2 * math.hypot(se_us, se_paper)
        out.append({
            "dataset": row["dataset"], "label": row["label"],
            "ours": row["diff"], "paper": effect,
            "same_sign": None if effect == 0 else bool(np.sign(row["diff"]) == np.sign(effect)),
            "gap": abs(row["diff"] - effect), "threshold": threshold,
            "compatible": bool(abs(row["diff"] - effect) <= threshold),
        })
    return pd.DataFrame(out)


# ------------------------------------------------------------ hypotheses

def _find(comp, dataset, group, label):
    rows = comp[(comp["dataset"] == dataset) & (comp["group"] == group)
                & (comp["label"] == label)]
    return rows.iloc[0] if len(rows) else None


def _status(checks):
    if any(c is None for c in checks):
        return "non valutabile"
    return "confermata" if all(checks) else "non confermata"


def hypotheses(comp):
    """Outcome of H1, H2, H3 with the rules written in docs/proposal.md."""
    results = []

    def swa(dataset):
        r = _find(comp, dataset, "single", "SWA")
        return None if r is None else bool(r["diff"] <= -10 and r["hi"] < 0)

    mu = _find(comp, "cnae-9", "single", "MU")
    h1 = {"mfeat-factors SWA <= -10": swa("mfeat-factors"),
          "cnae-9 SWA <= -10": swa("cnae-9"),
          "cnae-9 Mix-Up > 0": None if mu is None else bool(mu["lo"] > 0)}
    results.append(("H1", _status(list(h1.values())), h1))

    cnae = _find(comp, "cnae-9", "cocktail", "CT vs B0")
    phon = _find(comp, "phoneme", "cocktail", "CT vs B0")
    h2 = {"cnae-9 cocktail relevant gain":
              None if cnae is None else bool(cnae["verdict"] == "rilevante" and cnae["lo"] > 0),
          "phoneme cocktail negligible":
              None if phon is None else bool(phon["verdict"] == "trascurabile")}
    results.append(("H2", _status(list(h2.values())), h2))

    loo = comp[comp["group"] == "loo"]
    counts = {"pairs": len(loo),
              "trascurabile": int((loo["verdict"] == "trascurabile").sum()),
              "rilevante": int((loo["verdict"] == "rilevante").sum()),
              "inconcludente": int((loo["verdict"] == "inconcludente").sum())}
    if counts["pairs"] != 4 * len(exp.REGULARIZERS) + 4:
        status = "non valutabile"
    elif counts["trascurabile"] >= 13:
        status = "confermata"
    elif counts["rilevante"] >= 12:
        status = "smentita"
    else:
        status = "inconcludente"
    results.append(("H3", status, counts))
    return results


def format_hypotheses(results):
    lines = [f"# Esito delle ipotesi (margine ±{MARGIN:g} punti)", ""]
    for name, status, detail in results:
        lines.append(f"## {name}: {status}")
        lines += [f"- {k}: {v}" for k, v in detail.items()]
        lines.append("")
    if not paper.VERIFIED:
        lines.append("Attenzione: i numeri del paper non sono ancora verificati sul PDF.")
    return "\n".join(lines) + "\n"
