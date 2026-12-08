"""Training run and predictors, on random data only (fake_fold)."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch import nn

from regabl import experiments as exp
from regabl import results as res
from regabl import train as tr
from regabl.data import fake_fold
from regabl.model import build_mlp

B1 = {"lr": 0.03, "momentum": 0.9, "weight_decay": 1e-4, "units": 64, "layers": 6, "numeric": "standard",
      "dropout": None, "mixup_alpha": None}
CT = {**B1, "dropout": 0.2, "mixup_alpha": 0.2}
CT_ACTIVE = frozenset(exp.REGULARIZERS)


def small(n=200, fold=0):
    """First n training examples of the random credit-g fold (2 batches per epoch)."""
    data = fake_fold("credit-g", fold)
    return replace(data, X_train=data.X_train[:n], y_train=data.y_train[:n])


def same_history(a, b):
    return a.keys() == b.keys() and all(
        np.allclose(a[k], b[k], rtol=0, atol=0, equal_nan=True) for k in a)


def test_predictor_of_a_configuration():
    def of(config):
        return tr.predictor_of(exp.CONFIGS[config][0])

    assert of("B1") == of("B0+L2") == of("B1+DO") == "last"
    assert of("B1+SE") == of("CT-SWA") == "SE"
    assert of("B0+SWA") == of("CT-SE") == "SWA"
    assert of("CT") == of("CT-L2") == of("CT-MU") == "SE+SWA"


def test_random_streams_are_distinct_and_reproducible():
    streams = tr.random_streams(100)
    assert len(set(streams)) == 4
    assert streams == tr.random_streams(100) != tr.random_streams(101)


def test_scheduler_restarts_at_the_end_of_each_cycle():
    assert tr.SNAPSHOT_EPOCHS[-1] == tr.EPOCHS
    model = build_mlp(5, 2, 8)
    optimizer = tr.make_optimizer(model, B1)
    scheduler = tr.make_scheduler(optimizer)
    lrs, restarts = [], []
    for epoch in range(1, tr.EPOCHS + 1):
        lrs.append(optimizer.param_groups[0]["lr"])  # lr used during this epoch
        scheduler.step()
        if scheduler.T_cur == 0:
            restarts.append(epoch)
    assert tuple(restarts) == tr.SNAPSHOT_EPOCHS
    assert lrs[0] == lrs[15] == lrs[45] == B1["lr"]  # epochs 1, 16, 46
    for start, end in ((1, 15), (16, 45), (46, 105)):
        cycle = lrs[start - 1:end]
        assert all(a > b > 0 for a, b in zip(cycle, cycle[1:]))


def test_optimizer_groups():
    model = build_mlp(5, 2, 8, batch_norm=True)
    decayed, others = tr.make_optimizer(model, B1).param_groups
    assert decayed["weight_decay"] == B1["weight_decay"] and others["weight_decay"] == 0
    assert len(decayed["params"]) == 7 and len(others["params"]) == 7 + 2 * 6
    assert decayed["momentum"] == others["momentum"] == B1["momentum"]


def test_weighted_loss_and_mixup_loss():
    torch.manual_seed(0)
    logits, y, partner = torch.randn(10, 3), torch.randint(0, 3, (10,)), torch.randint(0, 3, (10,))
    w = torch.tensor([0.5, 1.0, 2.0])
    per_example = F.cross_entropy(logits, y, reduction="none")
    expected = (w[y] * per_example).sum() / w[y].sum()  # sum of the weights, as the authors
    assert torch.allclose(F.cross_entropy(logits, y, weight=w), expected)
    assert torch.allclose(tr.mixup_loss(logits, y, partner, 1.0, w),
                          F.cross_entropy(logits, y, weight=w))
    mixed = 0.3 * F.cross_entropy(logits, y, weight=w) + 0.7 * F.cross_entropy(logits, partner, weight=w)
    assert torch.allclose(tr.mixup_loss(logits, y, partner, 0.3, w), mixed)


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true")
def test_balanced_accuracy_matches_scikit_learn():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
    y[y == 3] = 2  # a class never in y, but predicted
    ours = tr.balanced_accuracy(torch.tensor(pred), torch.tensor(y), 4)
    assert ours == pytest.approx(balanced_accuracy_score(y, pred))


def test_ensemble_averages_the_probabilities():
    torch.manual_seed(0)
    models = [build_mlp(5, 3, 8) for _ in range(3)]
    X = torch.randn(20, 5)
    mean = torch.stack([F.softmax(m.eval()(X), dim=1) for m in models]).mean(0)
    assert torch.allclose(tr.log_probabilities(models, X).exp(), mean, atol=1e-6)


def test_a_run_gives_curves_and_metrics():
    run = tr.train_run(small(), frozenset(), B1, 100, curves=True)
    assert not run.diverged and run.epochs == tr.EPOCHS
    assert tuple(run.history) == res.CURVE_KEYS
    assert all(len(values) == tr.EPOCHS for values in run.history.values())
    assert set(run.metrics) == {"last"}
    for split in ("train", "eval"):
        values = run.metrics["last"][split]
        assert 0 <= values["bacc"] <= 1 and math.isfinite(values["loss"])
    # the last point of the curves is the "last" predictor
    assert run.history["train_loss"][-1] == pytest.approx(run.metrics["last"]["train"]["loss"])
    assert run.history["val_bacc"][-1] == pytest.approx(run.metrics["last"]["eval"]["bacc"])


def test_same_seed_same_run():
    a = tr.train_run(small(), CT_ACTIVE, CT, 100, curves=True)
    b = tr.train_run(small(), CT_ACTIVE, CT, 100, curves=True)
    c = tr.train_run(small(), CT_ACTIVE, CT, 101, curves=True)
    assert a.metrics == b.metrics and same_history(a.history, b.history)
    assert a.metrics != c.metrics


def test_predictors_do_not_change_the_training():
    data = small()
    alone = tr.train_run(data, CT_ACTIVE, CT, 100, predictors=("last",), curves=True)
    every = tr.train_run(data, CT_ACTIVE, CT, 100, predictors=tr.PREDICTORS, curves=True)
    assert same_history(alone.history, every.history)
    assert alone.metrics["last"] == every.metrics["last"]
    assert set(every.metrics) == set(tr.PREDICTORS)
    # SE and SWA in the configuration change only the predictor
    no_se_swa = tr.train_run(data, CT_ACTIVE - exp.PREDICTOR_ONLY, CT, 100, curves=True)
    assert same_history(alone.history, no_se_swa.history)


def test_snapshots_and_swa_without_batch_norm():
    trained = tr.fit(small(), frozenset(), B1, 100, curves=False, keep_swa=True)
    assert len(trained.snapshots) == 3
    final = dict(trained.model.named_parameters())
    for name, value in trained.snapshots[-1].named_parameters():
        assert torch.equal(value, final[name])
    swa = dict(trained.swa.module.named_parameters())
    for name, _ in trained.model.named_parameters():
        mean = torch.stack([dict(s.named_parameters())[name] for s in trained.snapshots]).mean(0)
        assert torch.allclose(swa[name], mean, atol=1e-6)
    assert tr.predictor_models(trained, "SE+SWA") == trained.snapshots[:2] + [trained.swa]


def test_swa_recomputes_batch_norm_on_the_training_set():
    data = small(200)
    active = frozenset({"BN", "SWA"})
    trained = tr.fit(data, active, B1, 100, curves=False, keep_swa=True)
    bn = [m for m in trained.swa.module if isinstance(m, nn.BatchNorm1d)]
    assert bn and all(m.num_batches_tracked == math.ceil(200 / tr.BATCH_SIZE) for m in bn)
    assert all(m.momentum == 0.1 for m in bn)  # restored after update_bn
    snapshot_bn = [m for m in trained.snapshots[-1] if isinstance(m, nn.BatchNorm1d)]
    assert not torch.equal(bn[0].running_mean, snapshot_bn[0].running_mean)


def test_batch_norm_of_swa_is_recomputed_on_shuffled_batches(monkeypatch):
    data = small(300)
    order = torch.argsort(data.y_train, stable=True)  # sorted by class, as mfeat-factors
    data = replace(data, X_train=data.X_train[order], y_train=data.y_train[order])
    seen = []
    monkeypatch.setattr(tr.swa_utils, "update_bn", lambda batches, model: seen.extend(batches))
    tr.fit(data, frozenset({"BN", "SWA"}), B1, 100, curves=False, keep_swa=True)
    assert [len(b) for b in seen] == [128, 128, 44]
    rows = torch.cat(seen)
    assert not torch.equal(rows, data.X_train)  # not in the order of the dataset
    assert torch.equal(rows[rows[:, 0].argsort()], data.X_train[data.X_train[:, 0].argsort()])


def test_non_finite_weights_count_as_divergence():
    model = build_mlp(5, 2, 8)
    assert tr.finite(torch.tensor(1.0), model)
    assert not tr.finite(torch.tensor(math.nan), model)
    with torch.no_grad():
        model[0].weight[0, 0] = math.nan  # e.g. left by the last step of an epoch
    assert not tr.finite(torch.tensor(1.0), model)


def test_regularizer_parameters_must_match_the_active_set():
    with pytest.raises(ValueError):
        tr.train_run(small(), frozenset({"DO"}), B1, 100, curves=False)
    with pytest.raises(ValueError):
        tr.train_run(small(), frozenset(), {**B1, "mixup_alpha": 0.2}, 100, curves=False)
    with pytest.raises(ValueError):
        tr.train_run(small(), frozenset({"XX"}), B1, 100, curves=False)
    with pytest.raises(ValueError):
        tr.train_run(small(), frozenset(), B1, 100, predictors=("best",), curves=False)
    with pytest.raises(TypeError):  # curves must be chosen: the eval set may be the test
        tr.train_run(small(), frozenset(), B1, 100)


def test_overfits_a_few_examples():
    data = small(32)  # random labels: only memorisation can fit them
    b0 = {**B1, "lr": 0.1, "weight_decay": 0.0, "units": 256}
    run = tr.train_run(data, frozenset(), b0, 100, curves=False)
    assert run.metrics["last"]["train"]["bacc"] == 1.0


def test_divergence_stops_the_run_and_is_saved_as_null():
    data = small()
    X = data.X_train.clone()
    X[0, 0] = math.inf
    run = tr.train_run(replace(data, X_train=X), CT_ACTIVE, CT, 100,
                       predictors=tr.PREDICTORS, curves=True)
    assert run.diverged and run.epochs == 1
    assert all(len(values) == 1 for values in run.history.values())
    for name in tr.PREDICTORS:
        record = res.make_record("credit-g", "CT", 0, "search", 100, CT,
                                 run.metrics[name]["train"], val=run.metrics[name]["eval"],
                                 seconds=run.seconds, device="cpu", commit="abc")
        assert record["train"] == record["val"] == {"bacc": None, "loss": None}


def test_a_run_of_the_grid_can_be_saved(tmp_path):
    params = exp.grid("CT")[0]
    run = tr.train_run(small(), CT_ACTIVE, params, 100, predictors=tr.PREDICTORS, curves=True)
    for config in ("CT", "CT-SE", "CT-SWA"):
        name = tr.predictor_of(exp.CONFIGS[config][0])
        record = res.make_record("credit-g", config, 0, "search", 100, params,
                                 run.metrics[name]["train"], val=run.metrics[name]["eval"],
                                 seconds=run.seconds, device="cpu", commit="abc")
        res.append_record(tmp_path, record)
        res.append_curve(tmp_path, record, run.history)
    assert len(res.load_all(tmp_path)) == 3
