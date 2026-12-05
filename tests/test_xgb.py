"""XGBoost with the protocol of the MLP (xgb.py)."""
import json
import subprocess
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xgboost
from sklearn.metrics import balanced_accuracy_score

from regabl import experiments as exp
from regabl import results as res
from regabl import search
from regabl import xgb
from regabl.data import fake_fold, make_fold

SMALL = {"learning_rate": 0.3, "max_depth": 3, "n_estimators": 100}
REPO = Path(__file__).resolve().parents[1]


def imbalanced(final=False):
    """Random binary data with about 1 positive in 4: class weights differ from 1."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 8)))
    y = (rng.random(500) < 0.25).astype(np.int64)
    return make_fold(X, y, [], 0, final)


@pytest.fixture(scope="module")
def binary():
    return imbalanced()


@pytest.fixture(scope="module")
def multiclass():
    return fake_fold("mfeat-factors", 0)


def fitted(data, seed=100, **changes):
    model = xgb.make_model(SMALL, seed)
    model.set_params(**changes)
    model.fit(data.X_train.numpy(), data.y_train.numpy(), sample_weight=xgb.sample_weights(data))
    return model


def margins(model, data):
    return model.predict(data.X_eval.numpy(), output_margin=True)


# ---------------------------------------------------------------- design

def test_grid_is_the_one_of_the_proposal():
    combinations = xgb.grid()
    assert len(combinations) == 18
    assert len({search.frozen(p) for p in combinations}) == 18
    assert combinations[0] == {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 100}
    assert combinations[1] == {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 300}
    assert combinations[-1] == {"learning_rate": 0.3, "max_depth": 10, "n_estimators": 300}
    assert all(xgb.fits(p) for p in combinations)


@pytest.mark.parametrize("change", [
    {"dataset": "digits"}, {"fold": 5}, {"phase": "rerun"}, {"seed": 101},
    {"phase": "final"},                                   # the final seed is 0
    {"params": {**SMALL, "max_depth": 4}},                # value outside the grid
    {"params": {**SMALL, "subsample": 0.8}},              # parameter outside the grid
    {"params": {"learning_rate": 0.3, "max_depth": 3}},   # parameter missing
])
def test_check_run_rejects_runs_outside_the_design(change):
    good = {"dataset": "credit-g", "fold": 0, "phase": "search", "seed": 100,
            "params": dict(SMALL)}
    xgb.check_run(**good)
    xgb.check_run(**{**good, "phase": "final", "seed": 0})
    with pytest.raises(ValueError):
        xgb.check_run(**{**good, **change})


# ---------------------------------------------------------------- one training

@pytest.mark.parametrize("name", ["binary", "multiclass"])
def test_seed_and_threads_do_not_change_the_model(name, request):
    data = request.getfixturevalue(name)
    reference = margins(fitted(data, seed=100), data)
    assert np.array_equal(reference, margins(fitted(data, seed=0), data))
    assert np.array_equal(reference, margins(fitted(data, seed=100, n_jobs=4), data))


def test_with_sampling_the_seed_would_matter(binary):
    """Control of the test above: it can see a difference when there is one."""
    first = fitted(binary, seed=100, subsample=0.5)
    second = fitted(binary, seed=0, subsample=0.5)
    assert not np.array_equal(margins(first, binary), margins(second, binary))


def tree_parameters(model):
    config = json.loads(model.get_booster().save_config())
    return config["learner"]["gradient_booster"]["tree_train_param"]


def test_no_row_or_column_sampling(binary):
    model = fitted(binary)
    tree = tree_parameters(model)
    for name in ("subsample", "colsample_bytree", "colsample_bylevel", "colsample_bynode"):
        assert float(tree[name]) == 1.0
    assert model.get_params()["tree_method"] == "hist"


def test_fixed_values_are_used_and_are_the_library_defaults(binary):
    """FIXED states the defaults: the YAML file reports the values really used."""
    ours = tree_parameters(fitted(binary))
    default = tree_parameters(xgboost.XGBClassifier(n_estimators=2).fit(
        binary.X_train.numpy(), binary.y_train.numpy()))
    for name, value in xgb.FIXED.items():
        if name not in ("tree_method", "n_jobs"):
            assert float(ours[name]) == float(default[name]) == value, name


def test_sample_weights_are_the_class_weights(binary):
    weights = xgb.sample_weights(binary)
    y = binary.y_train.numpy()
    assert np.array_equal(weights, binary.class_weights.numpy()[y])
    assert len(set(weights)) == 2  # the data are imbalanced
    assert weights.sum() == pytest.approx(len(y), rel=1e-5)
    for c in range(binary.n_classes):  # each class weighs N / K in all
        assert weights[y == c].sum() == pytest.approx(len(y) / binary.n_classes, rel=1e-5)


@pytest.mark.parametrize("name", ["binary", "multiclass"])
def test_log_probabilities_match_predict_proba(name, request):
    data = request.getfixturevalue(name)
    model = fitted(data)
    X = data.X_eval.numpy()
    log_probs = xgb.log_probabilities(model, X, data.n_classes)
    assert log_probs.shape == (len(X), data.n_classes) and log_probs.dtype == torch.float64
    np.testing.assert_allclose(log_probs.exp().numpy(), model.predict_proba(X), atol=1e-6)


def test_log_probabilities_stay_finite_for_extreme_margins():
    """A probability rounded to 0 would give an infinite loss with log(predict_proba)."""
    class Margins:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def predict(self, X, output_margin):
            assert output_margin
            return self.values

    two = xgb.log_probabilities(Margins([200.0, -200.0]), None, 2)
    assert torch.isfinite(two).all()
    assert two[0, 0].item() == pytest.approx(-200.0) and two[0, 1].item() == pytest.approx(0.0)
    many = xgb.log_probabilities(Margins([[300.0, 0.0, -300.0]]), None, 3)
    assert torch.isfinite(many).all() and many[0, 2].item() == pytest.approx(-600.0)


def test_metrics_are_those_of_the_mlp(binary):
    """Balanced accuracy and cross-entropy weighted by class, divided by the sum of weights."""
    model = fitted(binary)
    X, y = binary.X_eval.numpy(), binary.y_eval.numpy()
    found = xgb.evaluate(model, binary.X_eval, binary.y_eval, binary.class_weights,
                         binary.n_classes)
    proba = model.predict_proba(X).astype(np.float64)
    w = binary.class_weights.numpy().astype(np.float64)[y]
    expected = -(w * np.log(proba[np.arange(len(y)), y])).sum() / w.sum()
    assert found["loss"] == pytest.approx(expected, rel=1e-5)
    assert found["bacc"] == pytest.approx(balanced_accuracy_score(y, model.predict(X)))


def test_train_run_uses_the_weights_and_evaluates_both_sets(binary):
    run = xgb.train_run(binary, SMALL, 100)
    model = fitted(binary)

    def metrics(fitted_model, X, y):
        return xgb.evaluate(fitted_model, X, y, binary.class_weights, binary.n_classes)

    assert run.metrics["train"] == metrics(model, binary.X_train, binary.y_train)
    assert run.metrics["eval"] == metrics(model, binary.X_eval, binary.y_eval)
    unweighted = xgb.make_model(SMALL, 100).fit(binary.X_train.numpy(), binary.y_train.numpy())
    assert run.metrics["eval"] != metrics(unweighted, binary.X_eval, binary.y_eval)
    assert run.seconds > 0


# ---------------------------------------------------------------- selection

def row(params, bacc, loss, phase="search"):
    return {"phase": phase, "seed": 100, "params": params, "val": {"bacc": bacc, "loss": loss}}


def test_winner_ties_break_on_loss_then_grid_order():
    p = xgb.grid()
    rows = [row(p[3], 0.80, 0.5), row(p[1], 0.80, 0.5), row(p[2], 0.80, 0.4),
            row(p[0], 0.70, 0.1), row(p[4], None, None),
            {"phase": "final", "seed": 0, "params": p[5], "val": None}]
    assert xgb.select_winner(rows) == p[2]          # same accuracy, lower loss
    rows[2]["val"]["loss"] = 0.5
    assert xgb.select_winner(rows) == p[1]          # exact tie: grid order
    assert xgb.select_winner([row(p[0], None, None)]) is None


def test_equal_accuracies_with_float_noise_are_a_tie():
    p = xgb.grid()
    rows = [row(p[0], 0.9799999999999999, 0.3), row(p[1], 0.9800000000000001, 0.4)]
    assert xgb.select_winner(rows) == p[0]


# ---------------------------------------------------------------- protocol of one fold

def score(params):
    """Deterministic pseudo-random validation accuracy in [0.5, 0.9]."""
    return 0.5 + (zlib.crc32(repr(search.frozen(params)).encode()) % 1000) / 2500


class FakeTrain:
    """Stands in for xgb.train_run: no training, deterministic metrics, call log."""

    def __init__(self, events, fail_after=None, invalid=False):
        self.events, self.fail_after, self.invalid, self.calls = events, fail_after, invalid, 0

    def __call__(self, data, params, seed):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("interrupted")
        self.calls += 1
        self.events.append(("train", data.final, seed))
        bacc = float("nan") if self.invalid else score(params)
        values = {"bacc": bacc, "loss": 1.2 - bacc}
        return xgb.XGBRun({"train": dict(values), "eval": dict(values)}, 0.01)


def fake_loader(events):
    def load(dataset, fold, final=False):
        events.append(("load", final))
        return types.SimpleNamespace(final=final)
    return load


def run(root, events, **kwargs):
    kwargs.setdefault("train", FakeTrain(events))
    return xgb.run_fold(root, "credit-g", 0, load=fake_loader(events), commit="abc",
                        log=lambda message: None, **kwargs)


def saved(root):
    return res.read_records(res.result_path(root, "credit-g", xgb.CONFIG, 0))


def comparable(root):
    return sorted(repr((r["phase"], r["seed"], search.frozen(r["params"]), r["train"],
                        r["val"], r["test"])) for r in saved(root))


def test_protocol_of_one_fold(tmp_path):
    events = []
    summary = run(tmp_path, events)
    best = max(xgb.grid(), key=score)
    assert sum(score(p) == score(best) for p in xgb.grid()) == 1  # no tie in this test
    # the test set is loaded once, after the 18 search runs and the choice
    assert events == ([("load", False)] + [("train", False, 100)] * 18
                      + [("load", True), ("train", True, 0)])
    assert summary.winners == {"XGB": best} and summary.trained == summary.saved == 19
    rows = saved(tmp_path)
    search_rows = [r for r in rows if r["phase"] == "search"]
    final_rows = [r for r in rows if r["phase"] == "final"]
    assert sorted(search.frozen(r["params"]) for r in search_rows) == \
        sorted(search.frozen(p) for p in xgb.grid())
    assert len(final_rows) == 1 and final_rows[0]["params"] == best
    assert final_rows[0]["val"] is None and final_rows[0]["test"]["bacc"] == score(best)
    assert all(r["config"] == "XGB" and r["commit"] == "abc" and r["device"] == "cpu"
               and r["xgboost"] == xgboost.__version__ and "torch" not in r for r in rows)


def test_resume_trains_nothing_and_an_interruption_loses_nothing(tmp_path):
    run(tmp_path / "whole", [])
    again = []
    assert run(tmp_path / "whole", again).trained == 0 and again == []

    with pytest.raises(RuntimeError):
        run(tmp_path / "parts", [], train=FakeTrain([], fail_after=7))
    assert len(saved(tmp_path / "parts")) == 7
    resumed = []
    assert run(tmp_path / "parts", resumed).trained == 12
    assert comparable(tmp_path / "parts") == comparable(tmp_path / "whole")


def test_saved_run_outside_the_grid_stops_the_fold(tmp_path):
    values = {"bacc": 0.8, "loss": 0.4}
    record = xgb.make_record("credit-g", 0, "search", 100, SMALL, values, values,
                             seconds=1.0, commit="abc")
    record["params"] = {**SMALL, "max_depth": 4}  # as if the grid had changed since
    res.append_record(tmp_path, record)
    with pytest.raises(ValueError, match="design changed"):
        run(tmp_path, [])


def test_no_valid_search_run_gives_no_final_run(tmp_path):
    events = []
    summary = run(tmp_path, events, train=FakeTrain(events, invalid=True))
    assert summary.winners == {"XGB": None}
    assert ("load", True) not in events
    assert all(r["phase"] == "search" for r in saved(tmp_path))


def test_rows_are_read_with_those_of_the_mlp(tmp_path):
    run(tmp_path, [])
    values = {"bacc": 0.8, "loss": 0.4}
    mlp = res.make_record("credit-g", "B1", 0, "search", 100, exp.grid("B1")[0], values,
                          values, seconds=1.0, device="cpu", commit="abc", torch_version="x")
    res.append_record(tmp_path, mlp)
    table = res.load_all(tmp_path)
    boosted = table[table["config"] == "XGB"]
    assert len(boosted) == 19 and set(boosted["phase"]) == {"search", "final"}
    assert boosted["xgboost"].eq(xgboost.__version__).all() and boosted["torch"].isna().all()
    assert boosted["lr"].isna().all() and table.loc[table["config"] == "B1",
                                                    "learning_rate"].isna().all()
    # the MLP selection and its checks do not see the XGBoost rows
    assert len(res.load_selection_rows(tmp_path, "credit-g", "B1", 0)) == 1
    search.check_saved_rows(tmp_path, "credit-g", 0)


def test_whole_fold_with_real_training(tmp_path, monkeypatch):
    monkeypatch.setattr(xgb, "GRID", {"learning_rate": (0.3,), "max_depth": (2, 3),
                                      "n_estimators": (10,)})
    summary = xgb.run_fold(tmp_path, "credit-g", 0, load=lambda d, f, final: imbalanced(final),
                           commit="abc", log=lambda message: None)
    assert summary.trained == 3 and summary.winners["XGB"] in xgb.grid()
    final = [r for r in saved(tmp_path) if r["phase"] == "final"]
    assert len(final) == 1 and 0 <= final[0]["test"]["bacc"] <= 1
    assert all(r["train"]["loss"] is not None for r in saved(tmp_path))


def test_script_runs_only_the_models_asked(tmp_path):
    out = tmp_path / "pilot"
    done = subprocess.run(
        [sys.executable, "scripts/run_experiments.py", "--fake", "--models", "xgb",
         "--datasets", "credit-g", "--folds", "0", "--out", str(out)],
        cwd=REPO, capture_output=True, text=True, check=True)
    assert "models xgb," in done.stdout
    assert sorted(p.parent.name for p in out.glob("raw/*/*/fold0.jsonl")) == ["XGB"]
    assert len(res.read_records(out / "raw/credit-g/XGB/fold0.jsonl")) == 19


def test_import_order_is_read_from_sys_modules():
    assert xgb.torch_loaded_first({"torch": 0, "numpy": 0, "xgboost": 0})
    assert not xgb.torch_loaded_first({"xgboost": 0, "numpy": 0, "torch": 0})


def python(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


@pytest.mark.skipif(sys.platform != "darwin", reason="the crash is specific to macOS")
@pytest.mark.parametrize("code", ["import torch; import regabl.xgb",
                                  "import torch, xgboost; import regabl.xgb"])
def test_xgboost_after_torch_is_refused_on_macos(code):
    refused = python(code)
    assert refused.returncode != 0 and "import regabl" in refused.stderr


@pytest.mark.parametrize("code", ["import regabl.xgb, torch",
                                  "import xgboost, torch; import regabl.xgb"])
def test_xgboost_before_torch_is_accepted(code):
    fine = python(code)
    assert fine.returncode == 0, fine.stderr


def test_package_works_without_xgboost():
    """Without XGBoost (on macOS: no libomp) only xgb.py fails, not data or results."""
    blocked = "import sys; sys.modules['xgboost'] = None; "
    fine = python(blocked + "import regabl.data, regabl.results, regabl.search")
    assert fine.returncode == 0, fine.stderr
    refused = python(blocked + "import regabl.xgb")
    assert refused.returncode != 0 and "ModuleNotFoundError: import of xgboost" in refused.stderr


def test_training_needs_pytorch_on_one_thread(binary, monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    with pytest.raises(RuntimeError, match="one thread"):
        xgb.train_run(binary, SMALL, 100)
