"""Content of hyperparameters-setting.yaml, built from the code.

The file is written by scripts/write_hyperparameters.py and never edited by hand;
tests/test_hyperparameters.py checks that it matches the code.
"""
from regabl import experiments as exp
from regabl import train as tr
from regabl import xgb
from regabl.data import DATASETS, N_FOLDS, SPLIT_SEED
from regabl.model import dropout_after

HEADER = """\
# Hyperparameters of the experiments, with the ranges explored.
# Generated from the code by scripts/write_hyperparameters.py: do not edit by hand.
# Design and motivations: docs/proposal.md; choices: docs/decisions.md.
"""


def _all_layers():
    """Every number of hidden layers in the grids, in increasing order."""
    grids = [exp.GRID, *exp.DATASET_GRIDS.values()]
    return sorted({n for g in grids for n in g.get("layers", ())})


def describe():
    """Fixed settings, grids, configurations and protocol, as plain Python values."""
    return {
        "preprocessing": {
            "fitted_on": "training set of the fold (training + validation for the final runs)",
            "numerical_columns": "median imputation, then grid: numeric",
            "numeric": {
                "standard": "standardization (mean 0, standard deviation 1)",
                "quantile": "quantile transformation to a normal distribution "
                            "(scikit-learn QuantileTransformer, up to 1000 quantiles, "
                            "no subsampling)",
            },
            "categorical_columns": "missing values as a category, then one-hot (0/1)",
            "constant_columns": "removed",
        },
        "network": {
            "type": "MLP",
            "hidden_layers": "grid: layers",
            "units_per_hidden_layer": "grid: units",
            "hidden_layer": "Linear -> [BatchNorm] -> ReLU -> [Dropout]",
            "dropout_after_hidden_layers": {n: list(dropout_after(n)) for n in _all_layers()},
            "output": "Linear, softmax in the loss",
            "initialisation": "He (Kaiming normal) and zero bias on the hidden layers; "
                              "PyTorch default on the output layer",
        },
        "training": {
            "optimizer": "SGD with momentum (no Nesterov)",
            "learning_rate": "grid: lr",
            "momentum": "grid: momentum",
            "l2": "grid: weight_decay; coupled weight decay of SGD on the Linear weights only",
            "epochs": tr.EPOCHS,
            "early_stopping": False,
            "batch_size": tr.BATCH_SIZE,
            "last_smaller_batch": "kept",
            "learning_rate_schedule": {
                "name": "cosine annealing with warm restarts",
                "T_0": tr.T_0, "T_mult": tr.T_MULT, "eta_min": 0.0,
                "step": "end of every epoch",
            },
            "loss": "cross-entropy with class weights N / (K * n_c), divided by the sum "
                    "of the weights of the batch",
        },
        "regularizers": {
            "L2": "weight_decay > 0",
            "DO": "Dropout with rate dropout",
            "BN": "BatchNorm1d in every hidden layer",
            "MU": "Mix-Up on every batch, gamma ~ Beta(mixup_alpha, mixup_alpha)",
            "SE": "snapshot ensemble: mean of the softmax probabilities of the networks at "
                  f"epochs {list(tr.SNAPSHOT_EPOCHS)}",
            "SWA": f"average of the weights at epochs {list(tr.SNAPSHOT_EPOCHS)}; with BN, "
                   "BatchNorm statistics recomputed on the training set (train mode, Dropout "
                   "on, no Mix-Up)",
            "SE+SWA": "mean of the softmax probabilities of the snapshots at epochs "
                      f"{list(tr.SNAPSHOT_EPOCHS[:-1])} and of the SWA model",
        },
        "grid": {name: list(values) for name, values in exp.GRID.items()},
        "grid_datasets": [d for d in DATASETS if d not in exp.DATASET_GRIDS],
        "dataset_grids": {
            dataset: {
                "replaces": {name: list(values) for name, values in grid.items()},
                "excluded": [dict(entry) for entry in exp.EXCLUDED.get(dataset, ())],
                "combinations": {config: len(exp.grid(config, dataset))
                                 for config in exp.CONFIGS},
            }
            for dataset, grid in exp.DATASET_GRIDS.items()
        },
        "configurations": {
            config: {
                "regularizers": sorted(active),
                "weight_decay": rule,
                "combinations": len(exp.grid(config)),
                **({"search_runs_from": exp.SEARCH_FROM[config]}
                   if config in exp.SEARCH_FROM else {}),
            }
            for config, (active, rule) in exp.CONFIGS.items()
        },
        "model_selection": {
            "split": f"{N_FOLDS} stratified parts (seed {SPLIT_SEED}); in fold i the test "
                     f"is part i, the validation part (i + 1) mod {N_FOLDS}, the training "
                     f"the other {N_FOLDS - 2}",
            "metric": "validation balanced accuracy",
            "search_seeds": list(exp.PHASE_SEEDS["search"]),
            "rerun_top": exp.RERUN_TOP,
            "rerun_seeds": list(exp.PHASE_SEEDS["rerun"]),
            "winner": "best mean over the search and rerun seeds",
            "ties": ["balanced accuracy compared to 10 decimal places",
                     "lower mean validation weighted cross-entropy", "order of the grid"],
            "diverged_runs": "never chosen, nor a combination with a diverged seed; no "
                             "winner if no combination is left",
        },
        "model_assessment": {
            "training_set": "training + validation",
            "seeds": list(exp.PHASE_SEEDS["final"]),
            "evaluated_on": "test part, once",
        },
        "xgboost": {
            "model": "XGBClassifier (version in requirements.txt), same folds and "
                     "preprocessing as the MLP",
            "grid": {name: list(values) for name, values in xgb.GRID.items()},
            "combinations": len(xgb.grid()),
            "fixed": {**xgb.FIXED, "random_state": "seed of the run",
                      "early_stopping": False},
            "other_parameters": "XGBoost defaults (version in requirements.txt)",
            "objective": "binary:logistic with 2 classes, multi:softprob otherwise",
            "sample_weight": "class weights N / (K * n_c) of the training set",
            "numeric": "standard on every dataset",
            "model_selection": {
                "search_seed": xgb.PHASE_SEEDS["search"],
                "rerun": "none: without sampling the result does not depend on the seed",
                "metric": "validation balanced accuracy",
                "ties": ["balanced accuracy compared to 10 decimal places",
                         "lower validation weighted log-loss", "order of the grid"],
            },
            "model_assessment": {
                "training_set": "training + validation",
                "seeds": [xgb.PHASE_SEEDS["final"]],
                "evaluated_on": "test part, once",
            },
        },
    }
