import warnings

import numpy as np
import pytest

from regabl import analysis as an
from regabl import figures
from regabl import results as res
from test_analysis import GOOD, build

EXTRA = {"B1": {"dropout": None, "mixup_alpha": None}, "CT": {"dropout": 0.2, "mixup_alpha": 0.2}}


def add_curves(root, datasets, fold=1):
    for dataset in datasets:
        for config, extra in EXTRA.items():
            params = {**GOOD, "weight_decay": 1e-3, **extra}
            for seed, phase in ((100, "search"), (101, "rerun"), (102, "rerun"), (103, "rerun")):
                rec = res.make_record(dataset, config, fold, phase, seed, params,
                                      {"bacc": 0.9, "loss": 0.3}, val={"bacc": 0.75, "loss": 0.5},
                                      seconds=1, device="cpu", commit="abc")
                x = np.arange(105)
                history = {"train_loss": list(1 / (1 + x / 10)), "val_loss": list(1 / (1 + x / 20) + 0.2),
                           "train_bacc": list(0.9 - 0.4 / (1 + x / 5)),
                           "val_bacc": list(0.75 - 0.2 / (1 + x / 5) + 0.001 * seed)}
                res.append_curve(root, rec, history)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("figs")
    build(path)
    add_curves(path, ("phoneme", "cnae-9"))
    return path


def test_main_table(root):
    table = res.load_all(root)
    summary = an.summarize(table, an.winners(root))
    main = figures.main_table(summary)
    assert "Paper: XGBoost" in main.index
    assert main.loc["B0+SWA", ("cnae-9", "Paper")] == "50.0"  # 87.5 - 37.5
    assert main.loc["Paper: MLP", ("cnae-9", "Test")] == "87.5"
    assert main.loc["B1", ("phoneme", "Val")].startswith("75.0 ±")
    markdown = figures.table_markdown(main)
    assert markdown.count("\n") == len(main) + 2


def test_make_all_writes_files(root, tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        written = figures.make_all(root, tmp_path)
    for path in written:
        assert path.exists() and path.with_suffix(".pdf").exists()
        assert path.stat().st_size > 5000
    names = {p.name for p in written}
    assert {"effects.png", "cocktail_loo.png", "curves_phoneme.png", "curves_cnae-9.png",
            "agreement.png", "effects_vs_B1.png"} <= names
    # curves for the other two datasets were not saved: skipped with a warning
    assert sum("no curves for" in str(w.message) for w in caught) == 4
    assert (tmp_path / "poster" / "main_table.md").exists()


def test_curves_need_data(tmp_path):
    build(tmp_path, datasets=("credit-g",))
    with pytest.raises(ValueError):
        with pytest.warns(UserWarning):
            figures.plot_curves(tmp_path, "credit-g", 1, tmp_path / "x")
