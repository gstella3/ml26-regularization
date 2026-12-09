"""One-off checks of the training code, on digits and random data only (docs/model.md).

    python scripts/check_model.py sklearn   # simplified B0 against MLPClassifier
    python scripts/check_model.py b0grid    # real training of the B0 grid on digits
    python scripts/check_model.py timing    # time per run and estimate of the design

Never uses the 4 datasets of the experiments.
"""
import argparse
import math
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from torch import nn

from regabl import experiments as exp
from regabl import train as tr
from regabl.data import DATASETS, N_FOLDS, fake_fold, make_fold
from regabl.model import N_HIDDEN, build_mlp

SEEDS = tuple(range(6))
COMBOS = [(0.01, 0.5, 64), (0.1, 0.9, 64), (0.03, 0.9, 256), (0.01, 0.9, 256)]


def digits_fold():
    X, y = load_digits(return_X_y=True)
    return make_fold(pd.DataFrame(X), y.astype(np.int64), [], fold=0)


def glorot(model, generator):
    """scikit-learn's initialisation for ReLU: U(-b, b), b = sqrt(6 / (fan_in + fan_out))."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                bound = math.sqrt(6 / (m.in_features + m.out_features))
                nn.init.uniform_(m.weight, -bound, bound, generator=generator)
                nn.init.uniform_(m.bias, -bound, bound, generator=generator)


def bacc_train_val(data, predict):
    return [tr.balanced_accuracy(predict(X), y, data.n_classes)
            for X, y in ((data.X_train, data.y_train), (data.X_eval, data.y_eval))]


def simplified_b0(data, lr, momentum, units, seed, init="he"):
    """B0 with a constant learning rate and no class weights, as MLPClassifier."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = build_mlp(data.n_features, data.n_classes, units, generator=generator)
    if init == "glorot":
        glorot(model, generator)
    optimizer = tr.make_optimizer(model, {"lr": lr, "momentum": momentum, "weight_decay": 0.0})
    for _ in range(tr.EPOCHS):
        model.train()
        for idx in torch.randperm(len(data.X_train)).split(tr.BATCH_SIZE):
            optimizer.zero_grad()
            F.cross_entropy(model(data.X_train[idx]), data.y_train[idx]).backward()
            optimizer.step()
    return bacc_train_val(data, lambda X: tr.log_probabilities([model], X).argmax(1))


def sklearn_mlp(data, lr, momentum, units, seed):
    model = MLPClassifier(hidden_layer_sizes=(units,) * N_HIDDEN, solver="sgd", alpha=0.0,
                          batch_size=tr.BATCH_SIZE, learning_rate="constant",
                          learning_rate_init=lr, momentum=momentum, nesterovs_momentum=False,
                          max_iter=tr.EPOCHS, n_iter_no_change=tr.EPOCHS + 1, tol=0.0,
                          shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(data.X_train.numpy(), data.y_train.numpy())
    return bacc_train_val(data, lambda X: torch.from_numpy(model.predict(X.numpy())))


def summary(runs):
    """Mean train and validation (%) and number of runs at chance level (failed)."""
    runs = np.array(runs) * 100
    failed = int((runs[:, 0] < 20).sum())
    return f"{runs[:, 0].mean():5.1f} {runs[:, 1].mean():5.1f} {failed}/{len(runs)}"


def check_sklearn():
    data = digits_fold()
    print(f"digits fold 0: {len(data.X_train)} train, {len(data.X_eval)} validation, "
          f"{data.n_features} features; seeds {SEEDS}; balanced accuracy in %")
    print("constant lr, no class weights; columns: train, validation, failed runs")
    print("lr    mom  units | ours, He          | ours, Glorot      | MLPClassifier")
    for lr, momentum, units in COMBOS:
        cells = [summary([simplified_b0(data, lr, momentum, units, s, init) for s in SEEDS])
                 for init in ("he", "glorot")]
        cells.append(summary([sklearn_mlp(data, lr, momentum, units, s) for s in SEEDS]))
        print(f"{lr:<5} {momentum:<4} {units:<5} | " + " | ".join(f"{c:17}" for c in cells))


def check_b0grid():
    """The real training (cosine schedule, class weights) of the whole B0 grid on digits."""
    data = digits_fold()
    seeds = range(100, 106)
    print(f"B0 grid on digits fold 0, seeds {seeds.start}-{seeds.stop - 1}: "
          "validation balanced accuracy in % (D = diverged)")
    for params in exp.grid("B0"):
        runs = [tr.train_run(data, frozenset(), params, s, curves=False) for s in seeds]
        cells = ["D" if r.diverged else f"{r.metrics['last']['eval']['bacc'] * 100:.0f}"
                 for r in runs]
        print(f"lr={params['lr']:<4} mom={params['momentum']} units={params['units']:<3} "
              f"layers={params['layers']}: " + " ".join(cells))


def one_fold_trainings(dataset):
    """(training regularizers, (units, layers), phase, weight) of every training of one fold.

    Searches are shared between configurations with the same training (with the grids
    of experiments.py); reruns and finals use the winner, whose units and layers are
    unknown: every network size counts the same.
    """
    searches = {(exp.CONFIGS[c][0] - exp.PREDICTOR_ONLY, tuple(sorted(p.items())))
                for c in exp.CONFIGS for p in exp.grid(c, dataset)}
    jobs = [(regs, (dict(p)["units"], dict(p)["layers"]), "search", 1.0)
            for regs, p in searches]
    sizes = [(units, layers) for units in exp.GRID["units"] for layers in exp.GRID["layers"]]
    for config in exp.CONFIGS:
        regs = exp.CONFIGS[config][0] - exp.PREDICTOR_ONLY
        for size in sizes:
            jobs.append((regs, size, "rerun",
                         exp.RERUN_TOP * len(exp.PHASE_SEEDS["rerun"]) / len(sizes)))
            jobs.append((regs, size, "final", len(exp.PHASE_SEEDS["final"]) / len(sizes)))
    return jobs


def params_for(regs, size):
    units, layers = size
    return {"lr": 0.03, "momentum": 0.9, "weight_decay": 1e-4, "units": units,
            "layers": layers, "dropout": 0.2 if "DO" in regs else None,
            "mixup_alpha": 0.2 if "MU" in regs else None}


def check_timing(datasets=DATASETS):
    torch.set_num_threads(1)
    jobs = {dataset: one_fold_trainings(dataset) for dataset in datasets}
    n_runs = {dataset: sum(weight for *_, weight in found) for dataset, found in jobs.items()}
    print("trainings per fold: " + ", ".join(f"{d} {n:.0f}" for d, n in n_runs.items())
          + f"; in all: {sum(n_runs.values()) * N_FOLDS:.0f}")
    kinds = sorted({(regs, size) for found in jobs.values() for regs, size, *_ in found},
                   key=lambda k: (sorted(k[0]), k[1]))
    total = 0.0
    for dataset in datasets:
        data = fake_fold(dataset, 0)
        final = fake_fold(dataset, 0, final=True)
        seconds = {}
        for regs, size in kinds:
            run = tr.train_run(data, regs | exp.PREDICTOR_ONLY, params_for(regs, size), 100,
                               predictors=tr.PREDICTORS, curves=True)
            seconds[regs, size] = run.seconds
        ratio = len(final.X_train) / len(data.X_train)  # finals train on more examples
        fold = sum(weight * seconds[regs, size] * (ratio if phase == "final" else 1.0)
                   for regs, size, phase, weight in jobs[dataset])
        steps = tr.EPOCHS * -(-len(data.X_train) // tr.BATCH_SIZE)
        per_step = np.mean(list(seconds.values())) / steps * 1000
        print(f"{dataset:14} {steps:5d} steps/run, {min(seconds.values()):5.2f}-"
              f"{max(seconds.values()):5.2f} s/run, {per_step:4.2f} ms/step, "
              f"{fold * N_FOLDS / 3600:5.2f} h for 5 folds")
        total += fold * N_FOLDS
    print(f"total with one process: {total / 3600:.1f} h")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["sklearn", "b0grid", "timing"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="timing only: the datasets to measure")
    args = parser.parse_args()
    start = time.perf_counter()
    checks = {"sklearn": check_sklearn, "b0grid": check_b0grid,
              "timing": lambda: check_timing(args.datasets)}
    checks[args.check]()
    print(f"({time.perf_counter() - start:.0f} s, torch {torch.__version__})")


if __name__ == "__main__":
    main()
