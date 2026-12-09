"""Data loading, splitting and preprocessing.

Public interface (used by the training code):
    DATASETS, FoldData, load_fold(), fake_fold()
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

# OpenML task ids, from Table 9 of Kadra et al. (2021).
TASK_IDS = {
    "credit-g": 233088,
    "phoneme": 233103,
    "mfeat-factors": 233093,
    "cnae-9": 233108,
    "adult": 233099,
    "bank-marketing": 233110,
}
DATASETS = tuple(TASK_IDS)

# Expected (instances, input features, classes), checked after download.
EXPECTED_SHAPES = {
    "credit-g": (1000, 20, 2),
    "phoneme": (5404, 5, 2),
    "mfeat-factors": (2000, 216, 10),
    "cnae-9": (1080, 856, 9),
    "adult": (48842, 14, 2),
    "bank-marketing": (45211, 16, 2),
}

N_FOLDS = 5
SPLIT_SEED = 0  # fixed: it is NOT the training seed
# Saved split assignments (committed to Git). Assumes `pip install -e .`.
SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
MISSING_CATEGORY = "!missing!"  # same placeholder as the authors' setup
# Transformations of the numerical columns, after the median imputation (docs/data.md):
# "standard" (mean 0, standard deviation 1) or "quantile" (quantiles of a normal
# distribution). Both are fitted on the training set only.
NUMERIC = ("standard", "quantile")


@dataclass
class FoldData:
    """Preprocessed data of one fold. All tensors are on CPU."""

    X_train: torch.Tensor        # float32, (n_train, n_features)
    y_train: torch.Tensor        # int64, values in 0..n_classes-1
    X_eval: torch.Tensor         # validation set, or test set if final=True
    y_eval: torch.Tensor
    class_weights: torch.Tensor  # float32, (n_classes,)
    n_features: int
    n_classes: int


@lru_cache(maxsize=None)
def load_raw(dataset):
    """Download a dataset from OpenML (cached by openml and in memory).

    Returns (X: DataFrame, y: int64 array, categorical: list of column names).
    Callers must not modify the returned objects.
    """
    import openml  # imported here so that tests do not need network access

    task = openml.tasks.get_task(TASK_IDS[dataset])
    openml_dataset = task.get_dataset()
    X, target, is_categorical, _ = openml_dataset.get_data(
        target=openml_dataset.default_target_attribute
    )
    # Encode the labels as 0..K-1 (sorted by their string representation).
    classes, y = np.unique(np.asarray(target).astype(str), return_inverse=True)

    shape = (X.shape[0], X.shape[1], len(classes))
    if shape != EXPECTED_SHAPES[dataset]:
        raise ValueError(
            f"{dataset}: got (instances, features, classes)={shape}, "
            f"expected {EXPECTED_SHAPES[dataset]}"
        )
    categorical = [col for col, flag in zip(X.columns, is_categorical) if flag]
    return X, y.astype(np.int64), categorical


def assign_parts(y):
    """Assign each example to one of N_FOLDS stratified parts.

    Used once to create the split files (and for synthetic data).
    """
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    parts = np.empty(len(y), dtype=np.int64)
    for part, (_, idx) in enumerate(splitter.split(np.zeros(len(y)), y)):
        parts[idx] = part
    return parts


def save_splits(dataset, y, parts, directory=None):
    """Write one row per example: its part and its label (used as a check)."""
    directory = Path(directory or SPLITS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{dataset}.csv"
    pd.DataFrame({"part": parts, "label": y}).to_csv(path, index=False)
    return path


def load_splits(dataset, y, directory=None):
    """Read the saved parts and check that they match the labels `y`."""
    path = Path(directory or SPLITS_DIR) / f"{dataset}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `python scripts/make_splits.py` once, "
            "or `git pull` if the split files are already committed"
        )
    table = pd.read_csv(path)
    if len(table) != len(y) or not np.array_equal(table["label"].to_numpy(), y):
        raise ValueError(f"{path} does not match the data of {dataset}")
    return table["part"].to_numpy()


def split_indices(parts, fold):
    """Rotating split: 3 parts train, 1 validation, 1 test.

    Part `fold` is the test set and the following part is the validation set.
    """
    if fold not in range(N_FOLDS):
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}, got {fold}")
    val_part = (fold + 1) % N_FOLDS
    train = np.flatnonzero((parts != fold) & (parts != val_part))
    return train, np.flatnonzero(parts == val_part), np.flatnonzero(parts == fold)


def preprocess(X_fit, X_eval, categorical, numeric="standard"):
    """Fit the preprocessing on X_fit only, then apply it to both sets.

    Numerical columns: median imputation, then `numeric` (one of NUMERIC):
    standardization, or a quantile transformation to a normal distribution.
    Categorical columns: "!missing!" category + one-hot, values stay 0/1.
    Columns that are constant in X_fit are removed.
    Returns two float32 arrays with the same columns.
    """
    if numeric not in NUMERIC:
        raise ValueError(f"unknown numeric transformation {numeric!r}, choose from {NUMERIC}")
    numerical = [col for col in X_fit.columns if col not in categorical]
    fit_blocks, eval_blocks = [], []

    if numerical:
        fit_num = X_fit[numerical].astype(np.float64)
        eval_num = X_eval[numerical].astype(np.float64)
        # A column that is entirely missing in X_fit has no median: use 0.
        medians = fit_num.median().fillna(0.0)
        fit_num = fit_num.fillna(medians).to_numpy()
        eval_num = eval_num.fillna(medians).to_numpy()

        # Drop constant columns, then transform with X_fit statistics.
        keep = fit_num.max(axis=0) != fit_num.min(axis=0)
        fit_num, eval_num = fit_num[:, keep], eval_num[:, keep]
        if numeric == "standard":
            mean, std = fit_num.mean(axis=0), fit_num.std(axis=0)
            fit_blocks.append((fit_num - mean) / std)
            eval_blocks.append((eval_num - mean) / std)
        else:  # every example of X_fit is used: no subsampling, no randomness
            n = len(fit_num)
            quantile = QuantileTransformer(n_quantiles=min(1000, n), subsample=None,
                                           output_distribution="normal")
            fit_blocks.append(quantile.fit_transform(fit_num))
            eval_blocks.append(quantile.transform(eval_num))

    if categorical:
        def as_strings(frame):
            return frame[categorical].astype(object).fillna(MISSING_CATEGORY).astype(str)

        # Categories never seen in X_fit are encoded as all zeros.
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        fit_cat = encoder.fit_transform(as_strings(X_fit))
        eval_cat = encoder.transform(as_strings(X_eval))
        keep = fit_cat.max(axis=0) != fit_cat.min(axis=0)  # drop constant columns
        fit_blocks.append(fit_cat[:, keep])
        eval_blocks.append(eval_cat[:, keep])

    fit = np.hstack(fit_blocks)
    evaluation = np.hstack(eval_blocks)
    return fit.astype(np.float32), evaluation.astype(np.float32)


def compute_class_weights(y, n_classes):
    """Inverse class frequency, scaled so that balanced classes get weight 1."""
    counts = np.bincount(y, minlength=n_classes)
    if np.any(counts == 0):
        raise ValueError("a class is missing from the training data")
    return (len(y) / (n_classes * counts)).astype(np.float32)


def make_fold(X, y, categorical, fold, final=False, parts=None, numeric="standard"):
    """Split and preprocess already loaded data (see load_fold).

    If `parts` is None the parts are computed on the fly (synthetic data).
    """
    if parts is None:
        parts = assign_parts(y)
    train, val, test = split_indices(parts, fold)
    if final:
        fit_idx, eval_idx = np.sort(np.concatenate([train, val])), test
    else:
        fit_idx, eval_idx = train, val

    X_fit, X_eval = preprocess(X.iloc[fit_idx], X.iloc[eval_idx], categorical, numeric)
    n_classes = int(y.max()) + 1

    return FoldData(
        X_train=torch.from_numpy(X_fit),
        y_train=torch.from_numpy(y[fit_idx]),
        X_eval=torch.from_numpy(X_eval),
        y_eval=torch.from_numpy(y[eval_idx]),
        class_weights=torch.from_numpy(compute_class_weights(y[fit_idx], n_classes)),
        n_features=X_fit.shape[1],
        n_classes=n_classes,
    )


@lru_cache(maxsize=None)
def _cached_fold(dataset, fold, final, numeric):
    """Preprocess a fold once per process (at most 4 x 5 x 2 x 2 entries)."""
    X, y, categorical = load_raw(dataset)
    return make_fold(X, y, categorical, fold, final, parts=load_splits(dataset, y),
                     numeric=numeric)


def load_fold(dataset, fold, final=False, numeric="standard"):
    """Return the preprocessed data of one fold.

    Args:
        dataset: one of DATASETS.
        fold: 0..4.
        final: False -> X_train = training set,            X_eval = validation set
               True  -> X_train = training + validation,   X_eval = test set
        numeric: transformation of the numerical columns, one of NUMERIC.

    Notes:
        - Use final=True only for the final assessment.
        - Preprocessing and class weights are computed on X_train only.
        - n_features may differ between folds and between final=False/True.
        - Move the tensors to the GPU in the training code.
        - The preprocessing runs once per (dataset, fold, final, numeric) and is then
          cached. Every call returns fresh copies of the tensors, so in-place
          changes never leak into later runs. Still, call it once per fold and
          reuse the result across the grid search.
    """
    if dataset not in TASK_IDS:
        raise ValueError(f"unknown dataset {dataset!r}, choose from {DATASETS}")
    if numeric not in NUMERIC:
        raise ValueError(f"unknown numeric transformation {numeric!r}, choose from {NUMERIC}")
    cached = _cached_fold(dataset, fold, bool(final), numeric)
    return replace(
        cached,
        X_train=cached.X_train.clone(),
        y_train=cached.y_train.clone(),
        X_eval=cached.X_eval.clone(),
        y_eval=cached.y_eval.clone(),
        class_weights=cached.class_weights.clone(),
    )


def fake_fold(dataset="credit-g", fold=0, final=False, numeric="standard"):
    """Random data with the same interface, to develop the training code offline.

    Labels are random: accuracies obtained on it are meaningless.
    """
    n, n_features, n_classes = EXPECTED_SHAPES[dataset]
    rng = np.random.default_rng(fold)
    X = pd.DataFrame(rng.normal(size=(n, n_features)))
    y = (rng.permutation(n) % n_classes).astype(np.int64)
    return make_fold(X, y, [], fold, final, numeric=numeric)
