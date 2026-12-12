import pytest
import torch

from regabl import experiments as exp
from regabl import results as res

PARAMS = {"lr": 0.03, "momentum": 0.9, "weight_decay": 1e-3, "units": 64, "layers": 6,
          "numeric": "standard", "dropout": None, "mixup_alpha": None}
METRICS = {"bacc": 0.8, "loss": 0.4}


def record(config="B1", phase="search", seed=100, **params):
    values = {**PARAMS, **params}
    kwargs = {"test": METRICS} if phase == "final" else {"val": METRICS}
    return res.make_record("credit-g", config, 0, phase, seed, values, METRICS,
                           seconds=1.5, device="cpu", commit="abc", **kwargs)


def test_roundtrip_and_done_keys(tmp_path):
    first = record()
    assert first["torch"] == torch.__version__
    path = res.append_record(tmp_path, first)
    assert path == tmp_path / "raw" / "credit-g" / "B1" / "fold0.jsonl"
    assert res.read_records(path) == [first]
    key = res.run_key("search", 100, PARAMS)
    assert res.done_keys(tmp_path, "credit-g", "B1", 0) == {key}
    assert res.done_keys(tmp_path, "credit-g", "B1", 1) == set()


def test_duplicate_run_keeps_last(tmp_path):
    res.append_record(tmp_path, record())
    newer = record()
    newer["seconds"] = 9.0
    path = res.append_record(tmp_path, newer)
    assert res.read_records(path) == [newer]


def test_truncated_line_is_skipped(tmp_path):
    path = res.append_record(tmp_path, record())
    with open(path, "a") as handle:
        handle.write('{"schema": 1, "data')  # interrupted write
    res.append_record(tmp_path, record(lr=0.01))
    with pytest.warns(UserWarning):
        rows = res.read_records(path)
    assert [r["params"]["lr"] for r in rows] == [0.03, 0.01]


@pytest.mark.parametrize("config, params", [
    ("B1", {"dropout": 0.2}),
    ("B1+DO", {}),
    ("B1+MU", {}),
    ("B0", {}),
    ("CT", {"dropout": 0.2, "mixup_alpha": 0.2, "weight_decay": 0}),
    ("CT-L2", {"dropout": 0.2, "mixup_alpha": 0.2}),
    ("CT-DO", {"dropout": 0.2, "mixup_alpha": 0.2}),
    ("B1", {"lr": 0.05}),  # not in the grid
    ("B0+L2", {"weight_decay": 0}),
])
def test_inconsistent_params_rejected(config, params):
    with pytest.raises(ValueError):
        record(config, **params)


def test_every_config_has_valid_params():
    assert len(exp.CONFIGS) == 20
    for config, (active, decay_rule) in exp.CONFIGS.items():
        record(config,
               weight_decay=0 if decay_rule == "zero" else 1e-3,
               dropout=0.2 if "DO" in active else None,
               mixup_alpha=0.2 if "MU" in active else None)


def test_design_can_change_without_touching_results(tmp_path, monkeypatch):
    res.append_record(tmp_path, record())
    old_keys = res.done_keys(tmp_path, "credit-g", "B1", 0)
    # a new regularizer with its own parameter, and a new configuration
    monkeypatch.setitem(exp.REGULARIZERS, "CM", "cutmix_alpha")
    monkeypatch.setattr(exp, "PARAM_NAMES", exp.PARAM_NAMES + ("cutmix_alpha",))
    monkeypatch.setitem(exp.GRID, "cutmix_alpha", (1.0,))
    monkeypatch.setitem(exp.CONFIGS, "B1+CM", (frozenset(["CM"]), "any"))
    new = record("B1+CM", cutmix_alpha=1.0)
    res.append_record(tmp_path, new)
    # runs saved before the change are still recognised
    assert res.run_key("search", 100, {**PARAMS, "cutmix_alpha": None}) in old_keys
    assert set(res.load_all(tmp_path)["config"]) == {"B1", "B1+CM"}


def test_rows_saved_before_a_parameter_existed(tmp_path):
    old = record()
    old["params"] = {k: v for k, v in old["params"].items() if k != "numeric"}  # first run
    path = res.append_record(tmp_path, old)
    (row,) = res.read_records(path)
    assert row["params"]["numeric"] == "standard" == exp.PARAM_DEFAULTS["numeric"]
    assert res.done_keys(tmp_path, "credit-g", "B1", 0) == {res.run_key("search", 100, PARAMS)}
    assert exp.fits("B1", row["params"])  # in GRID once numeric has its default


def test_extra_metrics_are_kept(tmp_path):
    extra = {**METRICS, "accuracy": 0.9}
    row = res.make_record("credit-g", "B1", 0, "search", 100, PARAMS, extra,
                          val=extra, seconds=1, device="cpu", commit="abc")
    res.append_record(tmp_path, row)
    assert res.load_all(tmp_path).loc[0, "val_accuracy"] == 0.9


def test_phase_rules():
    assert record(phase="final", seed=0)["val"] is None
    assert record()["test"] is None
    with pytest.raises(ValueError):
        record(phase="search", seed=0)
    with pytest.raises(ValueError):  # test metrics during selection
        res.make_record("credit-g", "B1", 0, "search", 100, PARAMS, METRICS,
                        val=METRICS, test=METRICS, seconds=1, device="cpu")


def test_percent_rejected_and_nan_loss_stored_as_none():
    with pytest.raises(ValueError):
        res.make_record("credit-g", "B1", 0, "search", 100, PARAMS,
                        {"bacc": 80.0, "loss": 0.4}, val=METRICS,
                        seconds=1, device="cpu")
    diverged = res.make_record("credit-g", "B1", 0, "search", 100, PARAMS,
                               {"bacc": 0.5, "loss": float("nan")}, val=METRICS,
                               seconds=1, device="cpu", commit="abc")
    assert diverged["train"]["loss"] is None
    stopped = res.make_record("credit-g", "B1", 0, "search", 100, PARAMS,
                              {"bacc": float("nan"), "loss": float("nan")},
                              val={"bacc": float("nan"), "loss": float("nan")},
                              seconds=1, device="cpu", commit="abc")
    assert stopped["train"] == stopped["val"] == {"bacc": None, "loss": None}
    for bad in (float("nan"), float("inf")):  # bacc not finite but loss finite: a bug
        with pytest.raises(ValueError):
            res.make_record("credit-g", "B1", 0, "search", 100, PARAMS,
                            {"bacc": bad, "loss": 0.4}, val=METRICS,
                            seconds=1, device="cpu", commit="abc")


def test_b0_reuses_search_runs_of_b1(tmp_path):
    res.append_record(tmp_path, record(weight_decay=0))
    res.append_record(tmp_path, record(weight_decay=1e-3))
    res.append_record(tmp_path, record(phase="rerun", seed=101, weight_decay=0))
    res.append_record(tmp_path, record("B0", phase="rerun", seed=102, weight_decay=0))
    res.append_record(tmp_path, record("B0", phase="final", seed=0, weight_decay=0))
    rows = res.load_selection_rows(tmp_path, "credit-g", "B0", 0)
    assert sorted((r["phase"], r["seed"]) for r in rows) == [
        ("rerun", 102), ("search", 100)]
    assert all(r["config"] == "B0" and r["params"]["weight_decay"] == 0 for r in rows)


def test_b0_l2_reuses_search_runs_of_b1_with_positive_decay(tmp_path):
    res.append_record(tmp_path, record(weight_decay=0))
    res.append_record(tmp_path, record(weight_decay=1e-4))
    res.append_record(tmp_path, record(weight_decay=1e-2))
    rows = res.load_selection_rows(tmp_path, "credit-g", "B0+L2", 0)
    assert sorted(r["params"]["weight_decay"] for r in rows) == [1e-4, 1e-2]
    assert all(r["config"] == "B0+L2" for r in rows)


def test_load_all(tmp_path):
    assert res.load_all(tmp_path).empty
    res.append_record(tmp_path, record())
    res.append_record(tmp_path, record(phase="final", seed=0))
    table = res.load_all(tmp_path)
    assert len(table) == 2
    assert table.set_index("phase").loc["final", "test_bacc"] == 0.8


def test_curves(tmp_path):
    history = {name: [0.5, 0.4] for name in res.CURVE_KEYS}
    res.append_curve(tmp_path, record(), history)
    (row,) = res.read_curves(tmp_path, "credit-g", "B1", 0)
    assert row["val_loss"] == [0.5, 0.4]
    res.append_curve(tmp_path, record(lr=0.01),
                     {"val_loss": [0.123456, 0.0000123456, 0.0, float("nan")]})
    rounded = [r for r in res.read_curves(tmp_path, "credit-g", "B1", 0)
               if r["params"]["lr"] == 0.01]
    # 4 significant digits: a small loss is not rounded to zero
    assert rounded[0]["val_loss"] == [0.1235, 1.235e-05, 0.0, None]
    with pytest.raises(ValueError):
        res.append_curve(tmp_path, record(), {**history, "val_loss": [0.1]})
    with pytest.raises(ValueError):
        res.append_curve(tmp_path, record(phase="final", seed=0), history)
