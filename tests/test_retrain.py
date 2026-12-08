"""Curves of every configuration by retraining (retrain.py), on the fake results of
conftest: the fake trainings are deterministic, as the real ones on one machine."""
import math

import pytest

import fake_results
from regabl import experiments as exp
from regabl import results as res
from regabl import retrain


def test_every_winner_gets_its_four_selection_runs(fake, tmp_path):
    train = fake_results.FakeMLP()
    check = retrain.retrain_fold(fake.root, tmp_path, "cnae-9", 1, load=fake_results.loader,
                                 train=train)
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
            assert all(row[k] == old[row["seed"]][k] for k in res.CURVE_KEYS)


def test_done_folds_are_skipped(fake, tmp_path):
    retrain.retrain_fold(fake.root, tmp_path, "phoneme", 0, load=fake_results.loader,
                         train=fake_results.FakeMLP())
    again = fake_results.FakeMLP()
    check = retrain.retrain_fold(fake.root, tmp_path, "phoneme", 0,
                                 load=fake_results.loader, train=again)
    assert check.skipped and again.trainings == 0
    assert len(res.read_curves(tmp_path, "phoneme", "B0", 0)) == 4  # not appended twice
    assert retrain.check_rows([check]) == []


def test_no_winner_no_curves(fake, tmp_path):
    # credit-g fold 3: every run of BN alone diverges, so B0+BN and B1+BN have no winner
    retrain.retrain_fold(fake.root, tmp_path, "credit-g", 3, load=fake_results.loader,
                         train=fake_results.FakeMLP())
    for config in ("B0+BN", "B1+BN"):
        assert not res.result_path(tmp_path, "credit-g", config, 3, kind="curves").exists()
    assert res.read_curves(tmp_path, "credit-g", "CT", 3)


def test_differences_from_the_saved_runs_are_reported(fake, tmp_path):
    class Shifted(fake_results.FakeMLP):  # another machine: slightly different numbers
        def __call__(self, *args, **kwargs):
            run = super().__call__(*args, **kwargs)
            for metrics in run.metrics.values():
                metrics["eval"] = {k: v + 0.01 for k, v in metrics["eval"].items()}
            run.history["val_bacc"] = [v + 0.02 for v in run.history["val_bacc"]]
            return run

    check = retrain.retrain_fold(fake.root, tmp_path, "mfeat-factors", 2,
                                 load=fake_results.loader, train=Shifted())
    assert check.max_diff["bacc"] == pytest.approx(0.01)
    assert check.max_diff["loss"] == pytest.approx(0.01)
    assert check.curve_diff == pytest.approx(0.02, abs=1e-3)  # curves keep 4 digits
    row = retrain.check_rows([check])[0]
    assert row["dataset"] == "mfeat-factors" and row["fold"] == 2


def test_gap():
    assert retrain._gap(0.5, 0.25) == 0.25
    assert retrain._gap(None, math.nan) == 0.0  # both missing (diverged)
    assert retrain._gap(0.5, None) == math.inf


def test_runs_commit_and_training_code(tmp_path):
    assert retrain.runs_commit(tmp_path) is None
    (tmp_path / "DATA_KIND").write_text("real abc1234\n")
    assert retrain.runs_commit(tmp_path) == "abc1234"
    (tmp_path / "DATA_KIND").write_text("fake\n")
    assert retrain.runs_commit(tmp_path) is None
    assert retrain.changed_training_code("no-such-commit") is None
    assert retrain.changed_training_code("HEAD", repo=tmp_path) is None  # not a repository
