"""XGBoost with the protocol of the MLP, on the same folds (docs/search.md, section 8).

For one (dataset, fold):
1. search: each combination of GRID, trained on the training set (seed 100);
2. selection: the best validation balanced accuracy; ties: lower validation weighted
   log-loss, then the order of the grid (the same rule as the MLP);
3. final: the winner trained on training + validation (seed 0), tested once.
Without row or column sampling XGBoost is deterministic: the seed and the number of
threads do not change the result (docs/search.md, section 8). Every combination is
therefore trained once: no rerun with other seeds, one final run per fold.

Rows have the format of the MLP rows (docs/results.md), with the configuration "XGB",
in <root>/raw/<dataset>/XGB/fold<k>.jsonl; results.load_all reads both.
"""
import itertools
import sys
import time
from dataclasses import dataclass

import xgboost  # noqa: I001  (before torch: src/regabl/__init__.py)
import numpy as np
import torch

from regabl import results as res
from regabl import search
from regabl import train as tr
from regabl.data import DATASETS, N_FOLDS, load_fold


def torch_loaded_first(modules=None):
    """True if PyTorch was imported before XGBoost (sys.modules keeps the import order)."""
    names = list(sys.modules if modules is None else modules)
    return names.index("torch") < names.index("xgboost")


if sys.platform == "darwin" and torch_loaded_first():
    raise ImportError("on macOS XGBoost crashes if PyTorch is loaded first: import regabl "
                      "(or xgboost) before torch (src/regabl/__init__.py)")

CONFIG = "XGB"
# Values of the grid search, in this order (it breaks exact ties in model selection).
GRID = {
    "learning_rate": (0.03, 0.1, 0.3),
    "max_depth": (3, 6, 10),
    "n_estimators": (100, 300),
}
# Fixed parameters. Those after n_jobs have the default values of XGBoost 3.4.1, written
# here so that a new version cannot change them: no row or column sampling.
FIXED = {
    "tree_method": "hist", "n_jobs": 1,
    "subsample": 1.0, "colsample_bytree": 1.0, "colsample_bylevel": 1.0,
    "colsample_bynode": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0, "min_child_weight": 1.0,
    "gamma": 0.0, "max_bin": 256, "max_delta_step": 0.0,
}
PHASE_SEEDS = {"search": 100, "final": 0}  # deterministic: the seed changes nothing


def grid():
    """All combinations of GRID, in a fixed order."""
    names = list(GRID)
    return [dict(zip(names, values)) for values in itertools.product(*GRID.values())]


def fits(params):
    """True if `params` is a combination of GRID."""
    return set(params) == set(GRID) and all(params[name] in GRID[name] for name in GRID)


def check_run(dataset, fold, phase, seed, params):
    """Raise ValueError if a run is not part of the design."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if fold not in range(N_FOLDS):
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}, got {fold}")
    if phase not in PHASE_SEEDS:
        raise ValueError(f"phase must be one of {tuple(PHASE_SEEDS)}, got {phase!r}")
    if seed != PHASE_SEEDS[phase]:
        raise ValueError(f"phase {phase} uses seed {PHASE_SEEDS[phase]}, got {seed}")
    if not fits(params):
        raise ValueError(f"{params} is not a combination of the XGBoost grid {GRID}")


def make_model(params, seed):
    return xgboost.XGBClassifier(**params, **FIXED, random_state=seed)


def sample_weights(data):
    """Weight of each training example: the weight of its class, N / (K * n_c).

    As the weighted cross-entropy of the MLP. The weights sum to N, so the parameters
    measured in sums of hessians (reg_lambda, min_child_weight) keep their usual scale.
    """
    return data.class_weights.numpy()[data.y_train.numpy()]


def log_probabilities(model, X, n_classes):
    """Log of the predicted probabilities, from the margins (log-softmax in float64).

    log(predict_proba) would give log(0) = -inf for a probability rounded to zero.
    """
    margin = torch.from_numpy(np.asarray(model.predict(X, output_margin=True),
                                         dtype=np.float64))
    if n_classes == 2:  # binary:logistic: one margin, the logit of class 1
        margin = torch.stack([torch.zeros_like(margin), margin], dim=1)
    return torch.log_softmax(margin, dim=1)


def evaluate(model, X, y, class_weights, n_classes):
    """Balanced accuracy and weighted log-loss, as for the MLP (train.metrics)."""
    log_probs = log_probabilities(model, X.numpy(), n_classes)
    return tr.metrics(log_probs, y, class_weights.double(), n_classes)


@dataclass
class XGBRun:
    metrics: dict    # {"train": {"bacc", "loss"}, "eval": {"bacc", "loss"}}
    seconds: float


def check_threads():
    """XGBoost runs only with PyTorch on one thread (as every run: run_experiments.py).

    XGBoost and PyTorch use different OpenMP libraries: on macOS the first parallel
    PyTorch operation after an XGBoost training hangs (docs/search.md, section 8).
    """
    if torch.get_num_threads() != 1:
        raise RuntimeError("XGBoost runs with PyTorch on one thread: call "
                           "torch.set_num_threads(1) first, as run_experiments.py does")


def train_run(data, params, seed):
    """Train on data.X_train, evaluate on data.X_train and data.X_eval."""
    check_threads()
    start = time.perf_counter()
    model = make_model(params, seed)
    model.fit(data.X_train.numpy(), data.y_train.numpy(), sample_weight=sample_weights(data))
    metrics = {
        "train": evaluate(model, data.X_train, data.y_train, data.class_weights, data.n_classes),
        "eval": evaluate(model, data.X_eval, data.y_eval, data.class_weights, data.n_classes),
    }
    return XGBRun(metrics, time.perf_counter() - start)


def make_record(dataset, fold, phase, seed, params, train, val=None, test=None, *,
                seconds, commit=None):
    """Row of one XGBoost run, with the fields of results.make_record.

    "xgboost" (the version) takes the place of "torch".
    """
    params = {name: res.plain(value) for name, value in params.items()}
    check_run(dataset, fold, phase, seed, params)
    final = phase == "final"
    return {
        "schema": res.SCHEMA,
        "dataset": dataset,
        "config": CONFIG,
        "fold": int(fold),
        "phase": phase,
        "seed": int(seed),
        "params": params,
        "train": res.check_metrics("train", train, True),
        "val": res.check_metrics("val", val, not final),
        "test": res.check_metrics("test", test, final),
        "seconds": float(seconds),
        "commit": res.get_commit() if commit is None else str(commit),
        "device": "cpu",
        "xgboost": xgboost.__version__,
    }


def _grid_position(params):
    position = {search.frozen(p): i for i, p in enumerate(grid())}
    return position[search.frozen(params)]


def select_winner(rows):
    """Best valid search run: validation balanced accuracy, then loss, then grid order.

    Returns None if no search run is valid.
    """
    valid = [r for r in rows if r["phase"] == "search" and search.is_valid(r)]
    if not valid:
        return None
    best = min(valid, key=lambda r: search.order_key(r["val"]["bacc"], r["val"]["loss"],
                                                     _grid_position(r["params"])))
    return best["params"]


def check_saved_rows(root, dataset, fold):
    """Raise ValueError if a saved run is not in the current grid (the design changed)."""
    path = res.result_path(root, dataset, CONFIG, fold)
    for row in res.read_records(path):
        if not fits(row["params"]):
            raise ValueError(f"{path}: run with {row['params']}, not in the current XGBoost "
                             "grid: the design changed after these runs, use a new results "
                             "folder")


def run_fold(root, dataset, fold, *, load=load_fold, train=train_run, commit=None, log=print):
    """Run (or resume) the XGBoost protocol for one fold; returns a search.FoldSummary.

    `load(dataset, fold, final)` gives the data (load_fold, or fake_fold for the
    pilot); `train` is train_run (replaced only in tests). The test set is loaded only
    after the winner is chosen.
    """
    commit = res.get_commit() if commit is None else commit
    check_saved_rows(root, dataset, fold)
    path = res.result_path(root, dataset, CONFIG, fold)
    done = res.done_keys(root, dataset, CONFIG, fold)
    summary = search.FoldSummary()
    start = time.perf_counter()

    def run_and_save(data, phase, params):
        seed = PHASE_SEEDS[phase]
        run = train(data, params, seed)
        summary.trained += 1
        evaluation = {"test": run.metrics["eval"]} if phase == "final" else \
            {"val": run.metrics["eval"]}
        record = make_record(dataset, fold, phase, seed, params, run.metrics["train"],
                             **evaluation, seconds=run.seconds, commit=commit)
        res.append_record(root, record)
        done.add(res.run_key(phase, seed, params))
        summary.saved += 1

    def needed(phase, params):
        return res.run_key(phase, PHASE_SEEDS[phase], params) not in done

    # 1. search
    data = None
    for params in grid():
        if needed("search", params):
            if data is None:
                data = load(dataset, fold, final=False)
            run_and_save(data, "search", params)
    del data
    log(f"XGB search done: {summary.trained} trainings, "
        f"{time.perf_counter() - start:.0f} s")

    # 2. selection, before the test set is loaded
    winner = select_winner(res.read_records(path))
    summary.winners[CONFIG] = winner
    if winner is None:
        log("XGB: no winner (no valid search run), no final run")
        return summary

    # 3. final run: training + validation, evaluated on the test set
    if needed("final", winner):
        run_and_save(load(dataset, fold, final=True), "final", winner)
    log(f"XGB final done: {summary.trained} trainings, {time.perf_counter() - start:.0f} s")
    return summary
