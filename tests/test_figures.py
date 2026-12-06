"""Tables and figures (figures.py) and the whole script, on the fake results of conftest."""
import warnings

import pandas as pd
import pytest

from regabl import analysis as an
from regabl import figures
from regabl import paper
from test_analysis import run_script, script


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
    curves, final_val, n_runs = figures.curve_stats(fake.root, "cnae-9", "CT", 1, wins)
    assert n_runs == 4  # the winner's selection runs: seeds 100-103
    row = wins[(wins.dataset == "cnae-9") & (wins.config == "CT") & (wins.fold == 1)].iloc[0]
    assert final_val == pytest.approx(row["val_bacc"] / 100)
    mean, sd = curves["val_bacc"]
    assert mean[0] == pytest.approx(0.8 - 0.2 + 0.001 * 101.5)  # mean of seeds 100-103
    no_winner = wins.assign(winner=False)
    assert figures.curve_stats(fake.root, "cnae-9", "CT", 1, no_winner) is None


def test_whole_script_writes_every_file(fake, tmp_path):
    out = tmp_path / "analysis"
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every dataset has its curves: no warning
        assert run_script("--root", fake.root, "--out", out,
                          "--compact-configs", "B0", "CT", "XGB") == 0
    for name in script().CSV_TABLES:
        assert (out / f"{name}.csv").exists(), name
    poster, extra = out / "figures" / "poster", out / "figures" / "extra"
    for folder, names in ((poster, ("effects_matrix", "cocktail_loo", "curves_phoneme",
                                    "curves_cnae-9")),
                          (extra, ("effects", "xgb", "agreement", "effects_vs_B1",
                                   "curves_credit-g", "curves_mfeat-factors"))):
        for name in names:
            for suffix in (".png", ".pdf"):
                path = folder / f"{name}{suffix}"
                assert path.exists() and path.stat().st_size > 5000, path
    compact = pd.read_csv(poster / "main_table_compact.csv", header=[0, 1], index_col=0)
    assert list(compact.index) == ["B0", "CT", "XGB"]
    assert figures.TABLE_NOTE in (poster / "main_table.md").read_text()
    hyp = pd.read_csv(out / "hypotheses.csv")
    assert (hyp["outcome"] == "confirmed").all()


def test_figures_of_part_of_the_results(fake, tmp_path):
    """One dataset and two folds, without the fold of the curves: a warning, no curves."""
    tables = an.analyze(fake.root, ("credit-g",), (2, 3))
    with pytest.warns(UserWarning, match="fold 1 was not analysed"):
        written = figures.make_all(fake.root, tmp_path, tables, fold=1)
    assert {p.name for p in written} == {"effects_matrix.png", "effects.png",
                                         "cocktail_loo.png", "xgb.png", "agreement.png",
                                         "effects_vs_B1.png"}
    table = figures.main_table(tables["summary"])
    assert list(table.columns.get_level_values(0).unique()) == ["credit-g"]
    assert table.loc["B1+BN", ("credit-g", "Test")].endswith(" [1/2]")  # fold 3: no winner
    compact = pd.read_csv(tmp_path / "poster" / "main_table_compact.csv", header=[0, 1],
                          index_col=0)
    assert list(compact.index) == list(figures.COMPACT_ROWS)  # the rows fixed in advance
