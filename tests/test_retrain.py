"""Curves of every configuration by retraining (retrain.py), on the fake results of
conftest: the fake trainings are deterministic, as the real ones on one machine."""
import math
from dataclasses import replace

import pytest

import fake_results
from regabl import experiments as exp
from regabl import figures
from regabl import results as res
from regabl import retrain
from regabl import train as tr
from regabl.data import fake_fold

FAKE = {"load": fake_results.loader, "initial": fake_results.initial_point}


def test_every_winner_gets_its_four_selection_runs(fake, tmp_path):
    train = fake_results.FakeMLP()
    check = retrain.retrain_fold(fake.root, tmp_path, "cnae-9", 1, train=train, **FAKE)
    winners = fake.built.winners[("cnae-9", 1)]
    mlp = [c for c in exp.CONFIGS if winners.get(c) is not None]
    assert len(mlp) == len(exp.CONFIGS)
    assert check.curves == 4 * len(mlp) and not check.skipped
    assert check.max_diff == {"bacc": 0.0, "loss": 0.0} and check.curve_diff == 0.0
    # configurations that share a training (SE and SWA predictors) share the run
    assert check.trainings == train.trainings < check.curves
    for config in mlp:
        rows = res.read_curves(tmp_path, "cnae-9", config, 1)
        assert sorted(r["seed"] for r in rows) == [100, 101, 102, 103]
        assert all(r["params"] == winners[config] for r in rows)
    # B1 and CT: the same curves the runs saved
    for config in ("B1", "CT"):
        old = {r["seed"]: r for r in res.read_curves(fake.root, "cnae-9", config, 1)
               if r["params"] == winners[config]}
        for row in res.read_curves(tmp_path, "cnae-9", config, 1):
            assert all(row[k][1:] == old[row["seed"]][k] for k in res.CURVE_KEYS)
    # every retrained curve starts at epoch 0, with the network before training
    for config in mlp:
        for row in res.read_curves(tmp_path, "cnae-9", config, 1):
            assert row["epoch"] == list(range(fake_results.EPOCHS + 1))
            assert {k: row[k][0] for k in res.CURVE_KEYS} == fake_results.INITIAL_POINT


def test_done_folds_are_skipped(fake, tmp_path):
    retrain.retrain_fold(fake.root, tmp_path, "bank-marketing", 0, train=fake_results.FakeMLP(),
                         **FAKE)
    again = fake_results.FakeMLP()
    check = retrain.retrain_fold(fake.root, tmp_path, "bank-marketing", 0, train=again, **FAKE)
    assert check.skipped and again.trainings == 0
    assert len(res.read_curves(tmp_path, "bank-marketing", "B0", 0)) == 4  # not appended twice
    assert retrain.check_rows([check]) == []


def test_no_winner_no_curves(fake, tmp_path):
    # adult fold 3: every run of BN alone diverges, so B0+BN and B1+BN have no winner
    retrain.retrain_fold(fake.root, tmp_path, "adult", 3, train=fake_results.FakeMLP(),
                         **FAKE)
    for config in ("B0+BN", "B1+BN"):
        assert not res.result_path(tmp_path, "adult", config, 3, kind="curves").exists()
    assert res.read_curves(tmp_path, "adult", "CT", 3)


def test_differences_from_the_saved_runs_are_reported(fake, tmp_path):
    class Shifted(fake_results.FakeMLP):  # another machine: slightly different numbers
        def __call__(self, *args, **kwargs):
            run = super().__call__(*args, **kwargs)
            for metrics in run.metrics.values():
                metrics["eval"] = {k: v + 0.01 for k, v in metrics["eval"].items()}
            run.history["val_bacc"] = [v + 0.02 for v in run.history["val_bacc"]]
            return run

    check = retrain.retrain_fold(fake.root, tmp_path, "mfeat-factors", 2, train=Shifted(),
                                 **FAKE)
    assert check.max_diff["bacc"] == pytest.approx(0.01)
    assert check.max_diff["loss"] == pytest.approx(0.01)
    assert check.curve_diff == pytest.approx(0.02, abs=1e-3)  # curves keep 4 digits
    row = retrain.check_rows([check])[0]
    assert row["dataset"] == "mfeat-factors" and row["fold"] == 2


def test_epoch_zero_is_the_network_before_training():
    # learning rate 0 and no BatchNorm: the weights never change, so the curves of the
    # training stay at the values of epoch 0
    data = fake_fold("adult", 0)
    data = replace(data, X_train=data.X_train[:200], y_train=data.y_train[:200])
    regs = exp.CONFIGS["B0"][0]
    params = {**exp.grid("B0")[0], "lr": 0.0}
    run = tr.train_run(data, regs, params, 101, curves=True)
    point = retrain.initial_point(data, regs, params, 101)
    assert {k: run.history[k][-1] for k in res.CURVE_KEYS} == point
    # with Dropout and BatchNorm the network is built from the same seed as well
    ct = {**exp.grid("CT")[0], "lr": 0.0}
    point = retrain.initial_point(data, exp.CONFIGS["CT"][0], ct, 101)
    assert all(math.isfinite(v) for v in point.values())


def test_curves_figure_starts_at_epoch_zero(fake, tmp_path):
    retrain.retrain_fold(fake.root, tmp_path, "cnae-9", 1, train=fake_results.FakeMLP(), **FAKE)
    wins = fake.tables["winners"]
    curves, *_ = figures.curve_stats(tmp_path, "cnae-9", "CT", 1, wins)
    assert list(curves["epoch"][0]) == list(range(fake_results.EPOCHS + 1))
    assert curves["val_bacc"][0][0] == pytest.approx(fake_results.INITIAL_POINT["val_bacc"])
    saved, *_ = figures.curve_stats(fake.root, "cnae-9", "CT", 1, wins)  # the runs' curves
    assert list(saved["epoch"][0]) == list(range(1, fake_results.EPOCHS + 1))


def test_gap():
    assert retrain._gap(0.5, 0.25) == 0.25
    assert retrain._gap(None, math.nan) == 0.0  # both missing (diverged)
    assert retrain._gap(0.5, None) == math.inf


def test_fold_without_runs_is_not_a_check(tmp_path):
    check = retrain.retrain_fold(tmp_path / "none", tmp_path / "out", "cnae-9", 0,
                                 train=fake_results.FakeMLP(), **FAKE)
    assert check.no_winner and not check.skipped and check.trainings == 0
    assert retrain.check_rows([check]) == []
    assert not (tmp_path / "out").exists()


def test_check_file_is_merged_in_dataset_order(tmp_path):
    def check(dataset, fold):
        return {"dataset": dataset, "fold": fold, "trainings": 1, "curves": 1,
                "max_diff_bacc": 0.0, "max_diff_loss": 0.0, "max_diff_curves": 0.0}

    path = tmp_path / retrain.CHECK_FILE
    retrain.write_checks(path, [check("adult", 0)])
    retrain.write_checks(path, [check("cnae-9", 1), {**check("adult", 0), "curves": 2}])
    assert b"\r" not in path.read_bytes()  # the same file on every system
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(retrain.CHECK_FIELDS)
    # one row per (dataset, fold), the new one replacing the old, in the order of DATASETS
    assert [line.split(",")[:4] for line in lines[1:]] == [
        ["cnae-9", "1", "1", "1"], ["adult", "0", "1", "2"]]
