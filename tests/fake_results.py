"""Fake results with known effects, written by the real protocol (search.run_fold and
xgb.run_fold) with fake trainings: the analysis is tested on rows that follow the
protocol exactly, diverged runs and folds without a winner included.
"""
import math
import types
import zlib

import numpy as np

from regabl import results as res
from regabl import search
from regabl import train as tr
from regabl import xgb
from regabl.data import DATASETS, N_FOLDS

FOLD_SHIFT = [0.0, 0.5, -0.5, 1.0, -1.0]  # shared by all models, as a real split is
EPOCHS = 6                                # length of the fake curves
NONE, MU, CT = frozenset(), frozenset({"MU"}), frozenset({"DO", "BN", "MU"})
# Effects in points, by (dataset, training regularizers, predictor): the regularizers
# that change the training and the predictor identify the model.
EFFECTS = {
    ("mfeat-factors", NONE, "SWA"): -30.0,  # B0+SWA and B1+SWA
    ("cnae-9", NONE, "SWA"): -30.0,
    ("cnae-9", MU, "last"): 6.0,             # B0+MU and B1+MU
    ("cnae-9", CT, "SE+SWA"): 8.0,           # CT (and CT-L2, the same model without L2)
}
XGB_EFFECT = {"cnae-9": 5.0}                 # CT - XGB = +3 on cnae-9
NOISE = {("credit-g", frozenset({"DO"}), "last"): 3.0}  # B0+DO, B1+DO: wide intervals


def diverges(dataset, fold, regs, params, seed, final):
    """Diverged runs on credit-g only (H1 and H2 are not on credit-g):
    fold 3, BN alone: every run diverges -> B1+BN and B0+BN have no winner;
    fold 0, DO alone: every rerun with seed 101 diverges -> no winner either;
    fold 1, MU alone: final seed 2 diverges -> 4 final seeds left;
    fold 4, BN and MU (CT-DO): every final run diverges -> no test value."""
    if dataset != "credit-g":
        return False
    return ((fold == 3 and regs == {"BN"}) or (fold == 0 and regs == {"DO"} and seed == 101)
            or (fold == 1 and regs == MU and final and seed == 2)
            or (fold == 4 and regs == {"BN", "MU"} and final))


def score(*key):
    """Deterministic pseudo-random validation accuracy in [0.5, 0.9]."""
    return 0.5 + (zlib.crc32(repr(key).encode()) % 1000) / 2500


def noise(dataset, fold, *model, sd=0.2):
    rng = np.random.RandomState(zlib.crc32(repr((dataset, fold, *model)).encode()))
    return rng.normal(0, sd)


def seconds(regs, final):
    """Fake duration: 1 s plus 1 s per training regularizer; final runs 0.5 s more."""
    return 1.0 + len(regs) + (0.5 if final else 0.0)


def test_level(dataset, fold, seed, regs, predictor):
    model = (tuple(sorted(regs)), predictor)
    sd = NOISE.get((dataset, frozenset(regs), predictor), 0.2)
    return (80 + FOLD_SHIFT[fold] + EFFECTS.get((dataset, frozenset(regs), predictor), 0.0)
            + noise(dataset, fold, *model, sd=sd) + 0.05 * seed) / 100


class FakeMLP:
    """Stands in for train.train_run; records the trainings and their seconds."""

    def __init__(self, diverge=diverges):
        self.diverge, self.trainings, self.seconds = diverge, 0, 0.0

    def __call__(self, data, regs, params, seed, *, predictors, curves, device):
        diverged = self.diverge(data.dataset, data.fold, set(regs), params, seed, data.final)
        metrics = {}
        for name in predictors:
            if diverged:
                values = {"bacc": math.nan, "loss": math.nan}
            elif data.final:
                bacc = test_level(data.dataset, data.fold, seed, regs, name)
                values = {"bacc": bacc, "loss": 1.5 - bacc}
            else:
                bacc = score(search.frozen(params), seed, name)
                values = {"bacc": bacc, "loss": 1.2 - bacc}
            train = {"bacc": math.nan, "loss": math.nan} if diverged else {"bacc": 0.95, "loss": 0.2}
            metrics[name] = {"train": train, "eval": values}
        history = {}
        if curves:
            x = np.arange(EPOCHS)
            history = {"train_loss": list(1 / (1 + x)), "val_loss": list(1 / (1 + x) + 0.2),
                       "train_bacc": list(0.95 - 0.4 / (1 + x)),
                       "val_bacc": list(0.8 - 0.2 / (1 + x) + 0.001 * seed)}
        self.trainings += 1
        self.seconds += seconds(regs, data.final)
        return tr.RunResult(metrics, history, diverged, EPOCHS, seconds(regs, data.final))


INITIAL_POINT = {"train_loss": 1.5, "train_bacc": 0.5, "val_loss": 1.6, "val_bacc": 0.45}


def initial_point(data, regs, params, seed, device="cpu"):
    """Stands in for retrain.initial_point: the fake curves at epoch 0."""
    return dict(INITIAL_POINT)


class FakeXGB:
    """Stands in for xgb.train_run."""

    def __init__(self):
        self.trainings, self.seconds = 0, 0.0

    def __call__(self, data, params, seed):
        if data.final:
            bacc = (80 + FOLD_SHIFT[data.fold] + XGB_EFFECT.get(data.dataset, 0.0)
                    + noise(data.dataset, data.fold, "XGB")) / 100
        else:
            bacc = score(search.frozen(params), "XGB")
        values = {"bacc": bacc, "loss": 1.2 - bacc}
        self.trainings += 1
        self.seconds += 0.5
        return xgb.XGBRun({"train": {"bacc": 0.97, "loss": 0.1}, "eval": values}, 0.5)


def loader(dataset, fold, final=False, numeric="standard"):
    return types.SimpleNamespace(dataset=dataset, fold=fold, final=final, numeric=numeric)


def build(root, datasets=DATASETS, folds=range(N_FOLDS), diverge=diverges):
    """Write the fake results; returns the fake trainings and the winners of each fold."""
    mlp, boost, winners = FakeMLP(diverge), FakeXGB(), {}
    for dataset in datasets:
        for fold in folds:
            found = search.run_fold(root, dataset, fold, load=loader, train=mlp, commit="abc",
                                    log=lambda message: None).winners
            found.update(xgb.run_fold(root, dataset, fold, load=loader, train=boost,
                                      commit="abc", log=lambda message: None).winners)
            winners[(dataset, fold)] = found
    return types.SimpleNamespace(mlp=mlp, xgb=boost, winners=winners)


def rewrite(root, dataset, config, fold, keep):
    """Keep only the rows of one file for which keep(row) is true."""
    path = res.result_path(root, dataset, config, fold)
    rows = [r for r in res.read_records(path) if keep(r)]
    path.unlink()
    for row in rows:
        res.append_record(root, row)
