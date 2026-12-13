"""Time per run of the training code, on random data only, and estimate of the design.

    python scripts/check_model.py timing                      # the 4 datasets
    python scripts/check_model.py timing --datasets cnae-9    # some of them

Never uses the data of the experiments: random data with the same sizes (fake_fold).
"""
import argparse
import time

import numpy as np

from regabl import experiments as exp  # regabl first: it loads XGBoost before PyTorch
from regabl import train as tr
from regabl.data import DATASETS, N_FOLDS, fake_fold

import torch  # noqa: E402,I001  (after regabl, see src/regabl/__init__.py)


def one_fold_trainings():
    """(training regularizers, (units, layers), phase, weight) of every training of one fold
    (the same on every dataset).

    Searches are shared between configurations with the same training (with the grid
    of experiments.py); reruns and finals use the winner, whose units and layers are
    unknown: every network size counts the same.
    """
    searches = {(exp.CONFIGS[c][0] - exp.PREDICTOR_ONLY, tuple(sorted(p.items())))
                for c in exp.CONFIGS for p in exp.grid(c)}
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
    jobs = {dataset: one_fold_trainings() for dataset in datasets}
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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=["timing"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS),
                        help="the datasets to measure")
    args = parser.parse_args()
    start = time.perf_counter()
    check_timing(list(dict.fromkeys(args.datasets)))
    print(f"({time.perf_counter() - start:.0f} s, torch {torch.__version__})")


if __name__ == "__main__":
    main()
