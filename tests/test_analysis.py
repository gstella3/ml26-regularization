"""Analysis (analysis.py, run_analysis.py) on fake results with known effects, written by
the real protocol (tests/fake_results.py; the `fake` fixture is in conftest.py)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import fake_results as fr
from regabl import analysis as an
from regabl import experiments as exp
from regabl import results as res
from regabl import search
from regabl import xgb
from regabl.data import DATASETS

REPO = Path(__file__).resolve().parents[1]


def get(frame, **where):
    rows = frame
    for column, value in where.items():
        rows = rows[rows[column] == value]
    assert len(rows) == 1, where
    return rows.iloc[0]


def script():
    spec = importlib.util.spec_from_file_location("run_analysis",
                                                  REPO / "scripts" / "run_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(*argv):
    return script().main([str(a) for a in argv])


@pytest.fixture
def small(tmp_path):
    """credit-g, folds 0 and 1 only: for tests that change the files."""
    fr.build(tmp_path, datasets=("credit-g",), folds=(0, 1))
    return tmp_path


def problems(root):
    return an.check_completeness(root, ("credit-g",), (0, 1))["problems"]


# ---------------------------------------------------------------- rules

def test_nadeau_bengio_matches_hand_calculation():
    mean, se, lo, hi = an.nadeau_bengio([1, 2, 3, 4, 5])
    assert mean == 3
    assert se == pytest.approx(math.sqrt(0.45 * 2.5))
    assert lo == pytest.approx(3 - 2.7764451 * se, abs=1e-5)
    assert hi == pytest.approx(3 + 2.7764451 * se, abs=1e-5)


def test_nadeau_bengio_needs_two_folds():
    with pytest.raises(ValueError):
        an.nadeau_bengio([1.0])


@pytest.mark.parametrize("lo, hi, expected", [
    (-0.8, 0.9, "negligible"), (-1.0, 1.0, "negligible"),
    (1.2, 3.0, "relevant"), (-3.0, -1.5, "relevant"),
    (-0.5, 1.5, "inconclusive"), (1.0, 2.0, "inconclusive"), (-2.5, 0.5, "inconclusive"),
    (math.nan, math.nan, None)])
def test_verdict_with_the_margin_of_one_point(lo, hi, expected):
    assert an.MARGIN == 1.0
    assert an.verdict(lo, hi) == expected


def test_the_22_comparisons():
    pairs = an.pairs()
    assert len(pairs) == 22 and len(set(pairs)) == 22
    groups = pd.Series([p[0] for p in pairs]).value_counts().to_dict()
    assert groups == {"baseline": 1, "single": 6, "vs_B1": 5, "cocktail": 2, "loo": 6, "xgb": 2}
    assert ("single", "B0+L2", "B0", "WD") in pairs     # WD as the paper: decay always on
    assert ("baseline", "B1", "B0", "B1 vs B0") in pairs
    assert {p[1] for p in pairs} | {p[2] for p in pairs} == set(an.CONFIGS)


def test_verdicts_only_for_the_five_comparisons_of_h1_and_h2(fake):
    comp = fake.tables["comparisons"]
    assert "verdict" not in comp
    marked = comp[comp["hypothesis"] != ""]
    assert sorted(zip(marked["hypothesis"], marked["dataset"], marked["label"])) == [
        ("H1", "cnae-9", "MU"), ("H1", "cnae-9", "SWA"), ("H1", "mfeat-factors", "SWA"),
        ("H2", "cnae-9", "CT vs B0"), ("H2", "phoneme", "CT vs B0")]


# ----------------------------------------------------- checks and winners

def test_complete_results_have_no_problems_and_no_warnings(fake):
    report = an.check_completeness(fake.root)
    assert report["problems"] == [] and report["warnings"] == []
    assert len(report["folds"]) == len(DATASETS) * len(an.CONFIGS) * 5


def test_winners_are_those_of_the_runs(fake):
    wins = fake.tables["winners"]
    for (dataset, fold), found in fake.built.winners.items():
        assert set(found) == set(an.CONFIGS)
        for config, params in found.items():
            row = get(wins, dataset=dataset, config=config, fold=fold)
            assert row["winner"] == (params is not None)
            assert row["params"] == params


def test_training_and_validation_come_from_the_winners_selection_runs(fake):
    row = get(fake.tables["winners"], dataset="cnae-9", config="B1", fold=0)
    runs = [r for r in res.load_selection_rows(fake.root, "cnae-9", "B1", 0)
            if search.frozen(r["params"]) == search.frozen(row["params"])]
    assert sorted(r["seed"] for r in runs) == [100, 101, 102, 103]
    assert row["n_selection_runs"] == 4
    assert row["val_bacc"] == pytest.approx(100 * np.mean([r["val"]["bacc"] for r in runs]))
    assert row["train_bacc"] == pytest.approx(95.0)
    boost = get(fake.tables["winners"], dataset="cnae-9", config="XGB", fold=0)
    assert boost["n_selection_runs"] == 1 and boost["train_bacc"] == pytest.approx(97.0)
    assert boost["max_depth"] in xgb.GRID["max_depth"] and str(boost["max_depth"]).isdigit()


def test_summary(fake):
    summary, table = fake.tables["summary"], fake.tables["results"]
    row = get(summary, dataset="cnae-9", config="B0")
    final = table[(table.dataset == "cnae-9") & (table.config == "B0") & (table.phase == "final")]
    per_fold = final.groupby("fold")["test_bacc"].mean() * 100
    assert row["test_bacc"] == pytest.approx(per_fold.mean())
    assert row["test_sd_folds"] == pytest.approx(per_fold.std(ddof=1))
    assert row["test_sd_seeds"] == pytest.approx(0.05 * np.std(range(5), ddof=1))
    assert row["test_err"] == pytest.approx(100 - row["test_bacc"])
    assert row["val_err"] == pytest.approx(100 - row["val_bacc"])
    assert row["train_err"] == pytest.approx(5.0)
    assert (row["n_folds"], row["n_folds_expected"]) == (5, 5)
    assert math.isnan(get(summary, dataset="cnae-9", config="XGB")["test_sd_seeds"])  # one seed


def test_diverged_runs_and_folds_without_winner_are_counted(fake):
    summary, div = fake.tables["summary"], fake.tables["divergence"]

    def both(config):
        return get(summary, dataset="credit-g", config=config), \
            get(div, dataset="credit-g", config=config)

    # fold 3: every run of B1+BN diverges (B0+BN uses the same trainings)
    for config in ("B1+BN", "B0+BN"):
        s, d = both(config)
        assert (s["n_folds"], s["folds_without_winner"]) == (4, 1)
        assert d["diverged_search"] == len(exp.grid(config, "credit-g"))
        assert d["folds_without_winner"] == 1
    # fold 0: the reruns with seed 101 of B1+DO diverge: no winner either
    s, d = both("B1+DO")
    assert (s["n_folds"], s["folds_without_winner"]) == (4, 1)
    assert d["diverged_rerun"] == exp.RERUN_TOP and d["diverged_search"] == 0
    # fold 1: one final seed of B1+MU diverges; the fold keeps the 4 other seeds
    s, d = both("B1+MU")
    assert (s["n_folds"], s["final_diverged"], d["diverged_final"]) == (5, 1, 1)
    assert d["folds_without_test"] == 0  # one diverged seed does not remove the fold
    values = an.fold_values(fake.tables["results"], "credit-g", "B1+MU")
    expected = np.mean([fr.test_level("credit-g", 1, seed, fr.MU, "last")
                        for seed in (0, 1, 3, 4)]) * 100
    assert values[1] == pytest.approx(expected)
    # fold 4: every final run of CT-DO diverges: the fold has no test value
    s, d = both("CT-DO")
    assert (s["n_folds"], s["folds_without_winner"], s["final_diverged"]) == (4, 0, 5)
    assert (d["folds_without_test"], d["folds_without_winner"]) == (1, 0)


def test_comparisons_use_the_paired_folds(fake):
    comp, table = fake.tables["comparisons"], fake.tables["results"]
    row = get(comp, dataset="credit-g", group="loo", label="DO")
    assert row["n_folds"] == 4
    a = an.fold_values(table, "credit-g", "CT-DO")
    b = an.fold_values(table, "credit-g", "CT")
    assert row["diff"] == pytest.approx((a - b).dropna().mean())
    assert get(comp, dataset="credit-g", group="single", label="BN")["n_folds"] == 4
    assert get(comp, dataset="credit-g", group="xgb", label="CT vs XGB")["n_folds"] == 5


def test_known_effects_are_found(fake):
    comp = fake.tables["comparisons"]

    def diff(dataset, group, label):
        return get(comp, dataset=dataset, group=group, label=label)["diff"]

    assert diff("cnae-9", "single", "SWA") == pytest.approx(-30, abs=1)
    assert diff("cnae-9", "vs_B1", "MU") == pytest.approx(6, abs=1)
    assert diff("cnae-9", "loo", "DO") == pytest.approx(-8, abs=1)   # DO was helping
    assert diff("cnae-9", "loo", "L2") == pytest.approx(0)
    assert diff("cnae-9", "xgb", "CT vs XGB") == pytest.approx(3, abs=1)
    assert diff("phoneme", "baseline", "B1 vs B0") == pytest.approx(0)


# ------------------------------------------------------------ hypotheses

def test_hypotheses_with_the_fake_effects(fake):
    hyp = fake.tables["hypotheses"]
    assert list(hyp["hypothesis"]) == ["H1", "H1", "H1", "H2", "H2"]
    assert (hyp["outcome"] == "confirmed").all()
    assert list(hyp["verdict"]) == ["relevant"] * 4 + ["negligible"]
    assert list(hyp["comparison"]) == ["B0+SWA - B0", "B0+SWA - B0", "B0+MU - B0",
                                       "CT - B0", "CT - B0"]
    text = an.format_hypotheses(hyp)
    assert text.count("| confirmed |") == 5 and "±1 point" in text


@pytest.mark.parametrize("found, paper_effect, expected", [
    (("relevant", False), -28.5, "confirmed"), (("relevant", True), 6.94, "confirmed"),
    (("relevant", True), -28.5, "refuted"), (("relevant", False), 6.94, "refuted"),
    (("negligible", False), -37.5, "refuted"), (("inconclusive", True), 6.94, "inconclusive"),
    (None, 6.94, "not evaluable")])
def test_h1_outcomes(found, paper_effect, expected):
    assert an.h1_outcome(found, paper_effect) == expected


@pytest.mark.parametrize("dataset, found, expected", [
    ("cnae-9", ("relevant", True), "confirmed"), ("cnae-9", ("relevant", False), "refuted"),
    ("cnae-9", ("negligible", True), "refuted"), ("cnae-9", ("inconclusive", True), "inconclusive"),
    ("phoneme", ("negligible", False), "confirmed"), ("phoneme", ("relevant", True), "refuted"),
    ("phoneme", ("relevant", False), "refuted"), ("phoneme", ("inconclusive", False), "inconclusive"),
    ("phoneme", None, "not evaluable")])
def test_h2_outcomes(dataset, found, expected):
    assert an.h2_outcome(found, an.H2_EXPECTED[dataset]) == expected


def test_hypotheses_on_built_comparisons():
    def comp(diff, lo, hi):
        rows = [{"dataset": d, "group": g, "a": "x", "b": "y", "label": l, "n_folds": 5,
                 "diff": diff, "lo": lo, "hi": hi}
                for d, g, l in (("mfeat-factors", "single", "SWA"), ("cnae-9", "single", "SWA"),
                                ("cnae-9", "single", "MU"), ("cnae-9", "cocktail", "CT vs B0"),
                                ("phoneme", "cocktail", "CT vs B0"))]
        return pd.DataFrame(rows)

    up = an.hypotheses(comp(5.0, 3.0, 7.0))["outcome"].tolist()
    assert up == ["refuted", "refuted", "confirmed", "confirmed", "refuted"]
    flat = an.hypotheses(comp(0.1, -0.5, 0.7))["outcome"].tolist()
    assert flat == ["refuted", "refuted", "refuted", "refuted", "confirmed"]
    wide = an.hypotheses(comp(0.5, -3.0, 4.0))["outcome"].tolist()
    assert wide == ["inconclusive"] * 5


def test_too_few_folds_or_no_dataset_is_not_evaluable(fake):
    table = fake.tables["results"]
    comp = an.compare_all(table[table["fold"] == 2], datasets=("cnae-9",))
    assert (comp["n_folds"] == 1).all() and comp["lo"].isna().all() and comp["diff"].notna().all()
    hyp = an.hypotheses(comp)
    assert (hyp["outcome"] == "not evaluable").all()   # cnae-9: one fold; others: absent
    assert hyp["verdict"].isna().all()


def test_paper_comparison(fake):
    table = fake.tables["paper_comparison"].set_index(["dataset", "label"])
    assert len(table) == len(DATASETS) * 6
    swa = table.loc[("cnae-9", "SWA")]
    assert swa["same_sign"] and not swa["compatible"]   # -30 against -37.5, threshold ~6.6
    assert table.loc[("cnae-9", "MU")]["compatible"]     # +6 against +6.94
    assert table.loc[("credit-g", "SWA")]["same_sign"] is None  # the paper's effect is 0
    se = get(fake.tables["comparisons"], dataset="cnae-9", group="single", label="SWA")["se"]
    assert swa["threshold"] == pytest.approx(2 * math.hypot(se, 3.3))


# ------------------------------------------------------ model selection

def test_grid_boundary_of_grids_that_differ(monkeypatch):
    """Each winner is counted against the grid of its dataset; 'all' adds them up."""
    monkeypatch.setitem(exp.DATASET_GRIDS, "credit-g", {"lr": (0.01, 0.03, 0.3)})
    monkeypatch.setitem(exp.EXCLUDED, "credit-g", ())
    wins = pd.DataFrame({"dataset": ["credit-g", "cnae-9", "cnae-9"], "config": "B1",
                         "winner": True, "lr": [0.3, 0.1, 0.01], "momentum": 0.5,
                         "weight_decay": [0.0, 0.01, 0.0], "units": 64})
    bound = an.grid_boundary(wins)
    lr = get(bound, dataset="credit-g", config="B1", parameter="lr")
    assert (lr["high"], lr["at_low"], lr["at_high"]) == (0.3, 0, 1)
    lr = get(bound, dataset="all", config="B1", parameter="lr")
    assert lr["low"] == 0.01 and math.isnan(lr["high"])  # 0.3 or 0.1, by dataset
    assert (lr["at_low"], lr["at_high"], lr["n_winners"]) == (1, 2, 3)
    decay = get(bound, dataset="all", config="B1", parameter="weight_decay")
    assert (decay["low"], decay["high"], decay["at_low"], decay["at_high"]) == (0.0, 0.01, 2, 1)


def test_chosen_values(fake):
    chosen, wins = fake.tables["chosen_values"], fake.tables["winners"]
    sums = chosen.groupby(["dataset", "config", "parameter"]).agg(
        count=("count", "sum"), n=("n_winners", "first"))
    assert (sums["count"] == sums["n"]).all()
    assert set(chosen[chosen.config == "B0"]["parameter"]) == {"lr", "momentum", "units",
                                                               "layers", "numeric"}
    # cnae-9: momentum and units fixed, numeric standard only
    assert set(chosen[(chosen.config == "B0") & (chosen.dataset == "cnae-9")]["parameter"]) == {
        "lr", "layers"}
    assert set(chosen[chosen.config == "XGB"]["parameter"]) == set(xgb.GRID)
    b1 = wins[(wins.config == "B1") & (wins.dataset == "credit-g")]
    row = get(chosen, dataset="credit-g", config="B1", parameter="lr", value=0.01)
    assert row["count"] == (b1["lr"] == 0.01).sum() and row["n_winners"] == 5
    assert get(chosen, dataset="all", config="B1", parameter="lr",
               value=0.01)["n_winners"] == 5 * len(DATASETS)
    rate = chosen[(chosen.config == "B1+DO") & (chosen.parameter == "dropout")]
    wide = set(exp.DATASET_GRIDS["credit-g"]["dropout"])
    assert set(rate[rate.dataset == "cnae-9"]["value"]) == set(exp.GRID["dropout"])
    assert set(rate[rate.dataset == "credit-g"]["value"]) == wide
    every = set(exp.GRID["dropout"]).union(*(g.get("dropout", ())
                                             for g in exp.DATASET_GRIDS.values()))
    assert set(rate[rate.dataset == "all"]["value"]) == every  # every value of every grid


def test_grid_boundary_only_for_parameters_with_three_values(fake):
    bound = fake.tables["grid_boundary"]
    params = bound.groupby(["dataset", "config"])["parameter"].agg(set).to_dict()
    assert params["cnae-9", "B1"] == params["cnae-9", "CT"] == {"lr", "weight_decay"}
    assert params["cnae-9", "B0"] == {"lr"}
    assert params["cnae-9", "XGB"] == {"learning_rate", "max_depth"}
    # credit-g and phoneme have 3 values of dropout and mixup_alpha (DATASET_GRIDS)
    assert params["credit-g", "CT"] == {"lr", "weight_decay", "dropout", "mixup_alpha"}
    assert params["all", "CT"] == params["credit-g", "CT"]
    row = get(bound, dataset="all", config="B1", parameter="weight_decay")
    # the highest weight decay differs between datasets (credit-g 0.03): no common value
    assert row["low"] == 0.0 and math.isnan(row["high"])
    assert (bound["at_low"] + bound["at_high"] <= bound["n_winners"]).all()
    wins = fake.tables["winners"]
    b1 = wins[(wins.config == "B1") & wins.winner]
    assert row["at_low"] == (b1["weight_decay"] == 0.0).sum()
    row = get(bound, dataset="all", config="B1", parameter="lr")
    assert (row["low"], row["high"]) == (0.01, 0.1)
    assert row["at_high"] == (b1["lr"] == 0.1).sum()
    three = [d for d in DATASETS if len(exp.DATASET_GRIDS.get(d, {}).get("dropout", ())) >= 3]
    assert three == ["credit-g", "phoneme"]
    assert get(bound, dataset="all", config="CT", parameter="dropout")["n_winners"] == len(
        wins[(wins.config == "CT") & wins.winner & wins.dataset.isin(three)])
    assert get(bound, dataset="credit-g", config="B1+BN", parameter="lr")["n_winners"] == 4


# ------------------------------------------------------------------ times

def test_times_per_training_include_the_shared_trainings(fake):
    times = fake.tables["times_per_training"]

    def mean(config):
        return get(times, dataset="phoneme", config=config)["seconds_mean"]

    assert mean("B1") == mean("B0") == mean("B1+SE") == mean("B0+SWA") == 1.0  # rows of B1
    assert mean("CT") == mean("CT-SE") == 4.0 and mean("CT-DO") == 3.0
    assert mean("XGB") == 0.5
    assert get(times, dataset="phoneme", config="B0")["trainings"] == len(
        exp.grid("B0", "phoneme")) * 5


def test_total_time_counts_each_training_once(fake):
    total = fake.tables["times_total"]
    mlp = get(total, dataset="all", model="MLP")
    boost = get(total, dataset="all", model="XGB")
    assert mlp["trainings"] == fake.built.mlp.trainings
    assert mlp["seconds"] == pytest.approx(fake.built.mlp.seconds)
    assert boost["trainings"] == fake.built.xgb.trainings
    assert boost["seconds"] == pytest.approx(fake.built.xgb.seconds)
    assert mlp["versions"] == torch.__version__ and boost["versions"] == xgb.xgboost.__version__
    parts = total[(total.dataset != "all") & (total.model == "MLP")]
    assert parts["seconds"].sum() == pytest.approx(mlp["seconds"])
    assert set(parts["phase"]) == {"search", "rerun", "final"}


# -------------------------------------------------- missing runs: stop

def test_a_missing_final_run_stops_the_analysis(small):
    fr.rewrite(small, "credit-g", "B1", 0, lambda r: (r["phase"], r["seed"]) != ("final", 3))
    assert problems(small) == ["credit-g/B1/fold0: final seeds [3] missing"]
    with pytest.raises(ValueError, match="1 problems"):
        an.analyze(small, ("credit-g",), (0, 1))


def test_a_missing_rerun_stops_the_analysis(small):
    winner = an.fold_report(small, "credit-g", "CT", 1)["winner"]
    fr.rewrite(small, "credit-g", "CT", 1, lambda r: (r["phase"], r["seed"]) != ("rerun", 102)
               or r["params"] != winner)
    found = problems(small)
    assert len(found) == 1 and found[0].startswith("credit-g/CT/fold1: CT: runs missing for")


def test_a_missing_search_run_stops_the_analysis(small):
    first = exp.grid("B1", "credit-g")[0]  # weight_decay 0: also a search run of B0
    fr.rewrite(small, "credit-g", "B1", 0, lambda r: not (r["phase"] == "search"
                                                         and r["params"] == first))
    found = problems(small)
    assert "credit-g/B1/fold0: 1 of 200 search runs missing" in found
    assert "credit-g/B0/fold0: 1 of 40 search runs missing" in found


def test_a_missing_xgboost_run_stops_the_analysis(small):
    fr.rewrite(small, "credit-g", "XGB", 1, lambda r: r["phase"] != "final")
    assert problems(small) == ["credit-g/XGB/fold1: final seeds [0] missing"]


def test_final_runs_must_use_the_winner(small):
    winner = an.fold_report(small, "credit-g", "B1", 0)["winner"]
    other = next(p for p in exp.grid("B1", "credit-g") if p != winner)
    res.append_record(small, res.make_record(
        "credit-g", "B1", 0, "final", 0, other, {"bacc": 0.9, "loss": 0.3},
        test={"bacc": 0.8, "loss": 0.5}, seconds=1, device="cpu", commit="abc"))
    assert problems(small) == ["credit-g/B1/fold0: final runs with parameters other than "
                               "the winner's"]


def test_final_runs_without_a_winner_are_a_problem(small):
    assert an.fold_report(small, "credit-g", "B1+DO", 0)["winner"] is None  # fr.diverges
    params = exp.grid("B1+DO", "credit-g")[0]
    res.append_record(small, res.make_record(
        "credit-g", "B1+DO", 0, "final", 0, params, {"bacc": 0.9, "loss": 0.3},
        test={"bacc": 0.8, "loss": 0.5}, seconds=1, device="cpu", commit="abc"))
    assert problems(small) == ["credit-g/B1+DO/fold0: final runs without a winner"]


def test_runs_outside_the_grid_are_a_problem(small):
    path = res.result_path(small, "credit-g", "XGB", 0)
    row = res.read_records(path)[0]
    row["params"] = {**row["params"], "max_depth": 4}
    with open(path, "a") as handle:
        handle.write(json.dumps(row) + "\n")
    assert problems(small) == ["credit-g/XGB/fold0: runs outside the current grid (the design "
                               "changed after these runs)"]


def test_warnings_on_fake_results_and_mixed_versions(small):
    search.claim_root(small, "fake")
    rows = res.read_records(res.result_path(small, "credit-g", "CT", 1))
    fr.rewrite(small, "credit-g", "CT", 1, lambda r: False)
    for row in rows:
        res.append_record(small, {**row, "commit": "def-dirty", "torch": "0.0"})
    warnings = an.check_completeness(small, ("credit-g",), (0, 1))["warnings"]
    assert warnings[0].startswith("fake results")
    assert any("2 code versions" in w for w in warnings)
    assert any("uncommitted" in w for w in warnings)
    assert any(w.startswith("runs from torch") for w in warnings)


# ------------------------------------------------------------------ script

def test_script_on_part_of_the_results(small, tmp_path, capsys):
    out = tmp_path / "analysis"
    assert run_script("--root", small, "--out", out, "--datasets", "credit-g",
                      "--folds", 0, 1, "--no-figures") == 0
    for name in (*(f"{table}.csv" for table in script().CSV_TABLES), "hypotheses.md"):
        assert (out / name).exists(), name
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["dataset"]) == {"credit-g"} and (summary["n_folds_expected"] == 2).all()
    assert "params" not in pd.read_csv(out / "winners.csv")
    assert not (out / "figures").exists()


def test_script_stops_on_missing_runs(small, tmp_path, capsys):
    fr.rewrite(small, "credit-g", "B1", 0, lambda r: r["phase"] != "final")
    assert run_script("--root", small, "--out", tmp_path / "a", "--datasets", "credit-g",
                      "--folds", 0, 1, "--no-figures") == 1
    err = capsys.readouterr().err
    assert "analysis stopped" in err and "credit-g/B1/fold0: final seeds" in err
    assert not (tmp_path / "a").exists()


def test_script_on_the_whole_design_stops_if_folds_are_missing(small, tmp_path, capsys):
    assert run_script("--root", small, "--out", tmp_path / "a", "--no-figures") == 1
    assert "search runs missing" in capsys.readouterr().err
