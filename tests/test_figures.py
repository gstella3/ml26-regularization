"""Tables and figures (figures.py) and the whole script, on the fake results of conftest."""
import warnings

import pandas as pd
import pytest

import fake_results
from regabl import analysis as an
from regabl import figures
from regabl import paper
from regabl import retrain
from regabl.data import DATASETS, N_FOLDS
from test_analysis import run_script, script


def retrained(fake, out):
    """Curves of every configuration for the fake results, as scripts/retrain_curves.py."""
    checks = [retrain.retrain_fold(fake.root, out, d, f, load=fake_results.loader,
                                   train=fake_results.FakeMLP(),
                                   initial=fake_results.initial_point)
              for d in DATASETS for f in range(N_FOLDS)]
    pd.DataFrame(retrain.check_rows(checks)).to_csv(out / retrain.CHECK_FILE, index=False)
    return out


def test_main_table(fake):
    main = figures.main_table(fake.tables["summary"])
    assert list(main.index) == [*an.CONFIGS, *figures.PAPER_ROWS]
    assert len(main.columns) == len(DATASETS) * 4
    assert main.loc["B0+SWA", ("cnae-9", "Paper")] == "50.0"   # 87.5 - 37.5
    assert main.loc["B0+L2", ("adult", "Paper")] == "77.0"  # 76.89 + 0.10 (WD)
    assert main.loc["B1", ("adult", "Paper")] == ""         # no counterpart in the paper
    assert main.loc["Paper: MLP", ("cnae-9", "Test")] == "87.5"
    assert main.loc["B1", ("bank-marketing", "Train")] == "95.0 ± 0.0"
    assert "[" not in main.loc["B1", ("adult", "Test")]
    # folds without a value are marked [n/N]
    assert main.loc["B1+BN", ("adult", "Test")].endswith(" [4/5]")
    assert main.loc["B1+BN", ("adult", "Val")].endswith(" [4/5]")
    assert main.loc["CT-DO", ("adult", "Test")].endswith(" [4/5]")
    assert not main.loc["CT-DO", ("adult", "Val")].endswith("]")  # it has its winners
    assert figures.table_markdown(main).count("\n") == len(main) + 2


def test_compact_table_and_chosen_rows(fake):
    summary = fake.tables["summary"]
    compact = figures.main_table(summary, compact=True)
    assert len(compact.columns) == len(DATASETS) * 2
    assert set(compact.columns.get_level_values(1)) == {"Test", "Paper"}
    rows = ["B0", "CT", "XGB", "Paper: XGBoost"]
    chosen = figures.main_table(summary, rows, compact=True)
    assert list(chosen.index) == rows
    assert chosen.loc["Paper: XGBoost", ("cnae-9", "Test")] == "94.9"
    with pytest.raises(ValueError, match="unknown rows"):
        figures.main_table(summary, ["B0", "B2"])


def test_paper_value():
    assert figures.paper_value("cnae-9", "B0") == paper.TABLE2["cnae-9"]["MLP"]
    assert figures.paper_value("cnae-9", "B0+MU") == pytest.approx(87.50 + 6.94)
    assert figures.paper_value("cnae-9", "B0+L2") == pytest.approx(87.50 + 4.17)
    assert figures.paper_value("cnae-9", "B1") is None
    assert figures.paper_value("cnae-9", "CT") is None


def test_curves_use_the_winner(fake):
    wins = fake.tables["winners"]
    curves, final_val, n_runs, n_folds = figures.curve_stats(fake.root, "cnae-9", "CT", 1, wins)
    assert (n_runs, n_folds) == (4, 1)  # the winner's selection runs: seeds 100-103
    row = wins[(wins.dataset == "cnae-9") & (wins.config == "CT") & (wins.fold == 1)].iloc[0]
    assert final_val == pytest.approx(row["val_bacc"] / 100)
    mean, sd = curves["val_bacc"]
    assert mean[0] == pytest.approx(0.8 - 0.2 + 0.001 * 101.5)  # mean of seeds 100-103
    no_winner = wins.assign(winner=False)
    assert figures.curve_stats(fake.root, "cnae-9", "CT", 1, no_winner) is None


def test_curves_averaged_over_the_folds(fake):
    wins = fake.tables["winners"]
    folds = range(N_FOLDS)
    single = [figures.curve_stats(fake.root, "cnae-9", "CT", f, wins) for f in folds]
    curves, final_val, n_runs, n_folds = figures.curve_stats(fake.root, "cnae-9", "CT", folds,
                                                             wins)
    assert (n_runs, n_folds) == (4 * N_FOLDS, N_FOLDS)  # 4 selection runs in each fold
    # 4 runs in every fold: the mean of the 20 runs is the mean of the fold means
    for name in curves:
        assert curves[name][0] == pytest.approx(sum(s[0][name][0] for s in single) / N_FOLDS)
    assert final_val == pytest.approx(sum(s[1] for s in single) / N_FOLDS)
    # a fold without a winner: the mean uses the other folds
    no_fold3 = wins[~((wins.dataset == "cnae-9") & (wins.config == "CT") & (wins.fold == 3))]
    found = figures.curve_stats(fake.root, "cnae-9", "CT", folds, no_fold3)
    assert found[2:] == (4 * (N_FOLDS - 1), N_FOLDS - 1)
    assert figures.curve_stats(fake.root, "cnae-9", "CT", folds, wins.assign(winner=False)) is None


def test_best_configurations_on_validation():
    def row(config, val, without=0, dataset="cnae-9"):
        return {"dataset": dataset, "config": config, "model": an.model_of(config),
                "folds_without_winner": without, "val_bacc": val, "test_bacc": 100 - val}
    summary = pd.DataFrame([
        row("B0", 99.0),                  # the baseline is never one of the best
        row("XGB", 98.0),                 # not an MLP
        row("CT", 97.0, without=1),       # a fold without a winner
        row("B1+MU", 95.0 + 1e-12),       # equal to B1+DO to 10 decimals
        row("B1+DO", 95.0),
        row("CT-SWA", 94.0),
        row("B1", float("nan")),
        row("B1+BN", 99.5, dataset="adult")])
    # tie: B1+DO comes before B1+MU in CONFIGS; the test values play no part
    assert figures.best_on_validation(summary, "cnae-9") == [("B1+DO", 95.0),
                                                             ("B1+MU", 95.0 + 1e-12)]
    assert [c for c, _ in figures.best_on_validation(summary, "cnae-9", n=3)] == [
        "B1+DO", "B1+MU", "CT-SWA"]
    assert figures.best_on_validation(summary, "bank-marketing") == []


def test_learning_curves_of_the_best_configurations(fake, tmp_path, monkeypatch):
    curves_all = retrained(fake, tmp_path / "retrained")
    tables = {**fake.tables, "datasets": ("cnae-9",)}
    best = figures.best_on_validation(tables["summary"], "cnae-9")
    assert len(best) == figures.N_BEST_CURVES
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every configuration has its curves
        written = figures.write_curves(curves_all, tmp_path, tables)
    assert [p.name for p in written] == ["curves_cnae-9.png"]
    with pytest.raises(ValueError, match="at most 3"):
        figures.plot_curves(curves_all, "cnae-9", 0, tmp_path / "x", tables["winners"],
                            ("B0", "B1", "CT", "B1+DO"))
    # the legend: the baseline, then the best configurations with their validation value
    labels = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: labels.extend(
        t.get_text() for legend in fig.legends for t in legend.get_texts()))
    figures.write_curves(curves_all, tmp_path, tables)
    (first, v1), (second, v2) = best
    assert labels[:3] == ["B0 (baseline)", f"{first} (best on val, {v1:.1f})",
                          f"{second} (no. 2 on val, {v2:.1f})"]


def test_whole_script_writes_every_file(fake, tmp_path):
    out = tmp_path / "analysis"
    curves_all = retrained(fake, tmp_path / "retrained")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every dataset has its curves: no warning
        assert run_script("--root", fake.root, "--out", out, "--curves-all", curves_all,
                          "--compact-configs", "B0", "CT", "XGB") == 0
    for name in script().CSV_TABLES:
        assert (out / f"{name}.csv").exists(), name
    folder = out / "figures"
    names = ("effects_matrix", *(f"curves_{d}" for d in DATASETS))
    assert set(pd.read_csv(out / "summary.csv")["dataset"]) == set(DATASETS)
    for name in names:
        for suffix in (".png", ".pdf"):
            path = folder / f"{name}{suffix}"
            assert path.exists() and path.stat().st_size > 5000, path
    tables = {f"{t}.{s}" for t in ("main_table", "main_table_compact") for s in ("md", "csv")}
    assert {p.name for p in folder.iterdir()} == {
        *tables, *(f"{n}{s}" for n in names for s in (".png", ".pdf"))}
    compact = pd.read_csv(folder / "main_table_compact.csv", header=[0, 1], index_col=0)
    assert list(compact.index) == ["B0", "CT", "XGB"]
    assert figures.TABLE_NOTE in (folder / "main_table.md").read_text(encoding="utf-8")
    hyp = pd.read_csv(out / "hypotheses.csv")
    assert (hyp["outcome"] == "confirmed").all()


def test_figures_of_part_of_the_results(fake, tmp_path):
    """One dataset and two folds, without retrained curves: no learning curves."""
    tables = an.analyze(fake.root, ("adult",), (2, 3))
    with pytest.warns(UserWarning, match="no retrained curves"):
        written = figures.make_all(tmp_path, tables)
    assert [p.name for p in written] == ["effects_matrix.png"]
    table = figures.main_table(tables["summary"])
    assert list(table.columns.get_level_values(0).unique()) == ["adult"]
    assert table.loc["B1+BN", ("adult", "Test")].endswith(" [1/2]")  # fold 3: no winner
    compact = pd.read_csv(tmp_path / "main_table_compact.csv", header=[0, 1], index_col=0)
    assert list(compact.index) == list(figures.COMPACT_ROWS)  # the rows fixed in advance


def test_datasets_of_tables_and_matrix(fake, tmp_path, monkeypatch):
    """Tables and matrix show the analysed datasets, in the order of the analysis."""
    headers, tables = [], []
    monkeypatch.setattr(figures, "_save", lambda fig, path: headers.append(
        [t.get_text() for ax in fig.axes for t in ax.texts if t.get_text() in DATASETS]))
    for analysed in (fake.tables, an.analyze(fake.root, ("adult", "cnae-9"))):
        with pytest.warns(UserWarning, match="no retrained curves"):
            figures.make_all(tmp_path, analysed)
        table = pd.read_csv(tmp_path / "main_table.csv", header=[0, 1], index_col=0)
        tables.append(list(table.columns.get_level_values(0).unique()))
    assert headers == tables == [list(DATASETS), ["adult", "cnae-9"]]


def test_learning_curves_of_folds_without_a_winner(fake, tmp_path, monkeypatch):
    curves_all = retrained(fake, tmp_path / "retrained")
    wins = fake.tables["winners"]
    labels = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: labels.append(
        [t.get_text() for legend in fig.legends for t in legend.get_texts()]))
    # adult fold 3: BN alone always diverges, so B1+BN has no winner there
    with pytest.warns(UserWarning, match="no curves for adult/B1\\+BN, fold 3"):
        figures.plot_curves(curves_all, "adult", 3, tmp_path / "x", wins, ("B0", "B1+BN"))
    assert labels[-1][0] == "B0"
    # mean over the 5 folds: B1+BN from the 4 folds with a winner, said in the legend
    figures.plot_curves(curves_all, "adult", range(N_FOLDS), tmp_path / "x", wins,
                        ("B0", "B1+BN"))
    assert labels[-1][:2] == ["B0", "B1+BN (4/5 folds)"]


def test_retrain_notes(tmp_path):
    assert figures.retrain_notes(tmp_path) == {}
    pd.DataFrame({"dataset": ["cnae-9", "cnae-9", "bank-marketing", "adult"],
                  "fold": [0, 1, 0, 0], "max_diff_bacc": [0.0, 0.0, 0.03, 0.0],
                  "max_diff_loss": [0.0, 0.0, 0.01, 0.0],
                  "max_diff_curves": [0.0, 0.0, 0.0, 0.002]}).to_csv(
        tmp_path / retrain.CHECK_FILE, index=False)
    notes = figures.retrain_notes(tmp_path)
    assert "identical" in notes["cnae-9"]
    assert "different machine" in notes["bank-marketing"] and "3.0 points" in notes["bank-marketing"]
    assert "different machine" in notes["adult"]  # only the curves differ
