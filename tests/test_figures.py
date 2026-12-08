"""Tables and figures (figures.py) and the whole script, on the fake results of conftest."""
import re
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
                                   train=fake_results.FakeMLP())
              for d in DATASETS for f in range(N_FOLDS)]
    pd.DataFrame(retrain.check_rows(checks)).to_csv(out / retrain.CHECK_FILE, index=False)
    return out


def test_main_table(fake):
    main = figures.main_table(fake.tables["summary"])
    assert list(main.index) == [*an.CONFIGS, *figures.PAPER_ROWS]
    assert len(main.columns) == 4 * 4
    assert main.loc["B0+SWA", ("cnae-9", "Paper")] == "50.0"   # 87.5 - 37.5
    assert main.loc["B0+L2", ("credit-g", "Paper")] == "69.3"  # 69.41 - 0.11 (WD)
    assert main.loc["B1", ("credit-g", "Paper")] == ""         # no counterpart in the paper
    assert main.loc["Paper: MLP", ("cnae-9", "Test")] == "87.5"
    assert main.loc["B1", ("phoneme", "Train")] == "95.0 ± 0.0"
    assert "[" not in main.loc["B1", ("credit-g", "Test")]
    # folds without a value are marked [n/N]
    assert main.loc["B1+BN", ("credit-g", "Test")].endswith(" [4/5]")
    assert main.loc["B1+BN", ("credit-g", "Val")].endswith(" [4/5]")
    assert main.loc["CT-DO", ("credit-g", "Test")].endswith(" [4/5]")
    assert not main.loc["CT-DO", ("credit-g", "Val")].endswith("]")  # it has its winners
    assert figures.table_markdown(main).count("\n") == len(main) + 2


def test_compact_table_and_chosen_rows(fake):
    summary = fake.tables["summary"]
    compact = figures.main_table(summary, compact=True)
    assert len(compact.columns) == 4 * 2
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
    names = ("effects_matrix", "cocktail_loo", "overview", "scores",
             *(f"curves_{d}" for d in DATASETS), *(f"curves_all_{d}" for d in DATASETS))
    for name in names:
        for suffix in (".png", ".pdf"):
            path = folder / f"{name}{suffix}"
            assert path.exists() and path.stat().st_size > 5000, path
    tables = {f"{t}.{s}" for t in ("main_table", "main_table_compact") for s in ("md", "csv")}
    assert {p.name for p in folder.iterdir()} == {
        "curves_all_folds.pdf", *tables, *(f"{n}{s}" for n in names for s in (".png", ".pdf"))}
    pages = re.findall(rb"/Type\s*/Page\b(?!s)", (folder / "curves_all_folds.pdf").read_bytes())
    assert len(pages) == len(DATASETS) * N_FOLDS  # one page per (dataset, fold)
    compact = pd.read_csv(folder / "main_table_compact.csv", header=[0, 1], index_col=0)
    assert list(compact.index) == ["B0", "CT", "XGB"]
    assert figures.TABLE_NOTE in (folder / "main_table.md").read_text()
    hyp = pd.read_csv(out / "hypotheses.csv")
    assert (hyp["outcome"] == "confirmed").all()


def test_figures_of_part_of_the_results(fake, tmp_path):
    """One dataset and two folds, without retrained curves: B1/CT curves over those folds."""
    tables = an.analyze(fake.root, ("credit-g",), (2, 3))
    with pytest.warns(UserWarning, match="no retrained curves"):
        written = figures.make_all(fake.root, tmp_path, tables)
    assert {p.name for p in written} == {"effects_matrix.png", "cocktail_loo.png",
                                         "overview.png", "scores.png", "curves_credit-g.png"}
    table = figures.main_table(tables["summary"])
    assert list(table.columns.get_level_values(0).unique()) == ["credit-g"]
    assert table.loc["B1+BN", ("credit-g", "Test")].endswith(" [1/2]")  # fold 3: no winner
    compact = pd.read_csv(tmp_path / "main_table_compact.csv", header=[0, 1], index_col=0)
    assert list(compact.index) == list(figures.COMPACT_ROWS)  # the rows fixed in advance


def test_figures_not_in_make_all_still_work(fake, tmp_path):
    comp = fake.tables["comparisons"]
    assert figures.plot_effects(comp, tmp_path / "effects").exists()
    assert figures.plot_effects(comp, tmp_path / "vs_b1", group="vs_B1").exists()
    assert figures.plot_xgb(comp, tmp_path / "xgb").exists()
    assert figures.plot_agreement(fake.tables["paper_comparison"], tmp_path / "agr").exists()


def test_curves_of_every_configuration(fake, tmp_path):
    curves_all = retrained(fake, tmp_path / "retrained")
    wins = fake.tables["winners"]
    fig = figures.curves_all_figure(curves_all, "credit-g", 3, wins)
    titles = {ax.get_title() for ax in fig.axes}
    assert "B1+BN: no winner" in titles  # credit-g fold 3: BN alone always diverges
    assert any(t.startswith("CT  (val ") for t in titles)
    assert "fold 3" in fig._suptitle.get_text()
    # mean over the 5 folds: B1+BN from the 4 folds with a winner, said in its title
    fig = figures.curves_all_figure(curves_all, "credit-g", range(N_FOLDS), wins)
    titles = {ax.get_title() for ax in fig.axes}
    assert any(t.startswith("B1+BN  (val ") and t.endswith("4/5 folds)") for t in titles)
    assert any(t.startswith("CT  (val ") and "folds" not in t for t in titles)
    assert "mean over 5 folds" in fig._suptitle.get_text()
    written = figures.write_curves_all(curves_all, tmp_path / "out", wins, ["cnae-9"], [0, 1])
    assert [p.name for p in written] == ["curves_all_cnae-9.png"]
    pages = re.findall(rb"/Type\s*/Page\b(?!s)",
                       (tmp_path / "out" / "curves_all_folds.pdf").read_bytes())
    assert len(pages) == 2  # one page per fold


def test_retrain_notes(tmp_path):
    assert figures.retrain_notes(tmp_path) == {}
    pd.DataFrame({"dataset": ["cnae-9", "cnae-9", "phoneme"], "fold": [0, 1, 0],
                  "max_diff_bacc": [0.0, 0.0, 0.03]}).to_csv(tmp_path / retrain.CHECK_FILE,
                                                             index=False)
    notes = figures.retrain_notes(tmp_path)
    assert "identical" in notes["cnae-9"]
    assert "another machine" in notes["phoneme"] and "3.0 points" in notes["phoneme"]
