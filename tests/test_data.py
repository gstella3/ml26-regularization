"""Tests for regabl.data. They use synthetic data and need no network,
except the last one, enabled with RUN_OPENML_TESTS=1."""
import os

import numpy as np
import pandas as pd
import pytest

from regabl import data


def toy_data(n=200):
    rng = np.random.default_rng(0)
    y = (rng.permutation(n) % 2).astype(np.int64)
    num = rng.normal(size=n)
    num[::11] = np.nan
    cat = rng.choice(["a", "b", "c"], size=n).astype(object)
    cat[::13] = None
    X = pd.DataFrame({"num": num, "cat": pd.Categorical(cat), "const": np.ones(n)})
    return X, y, ["cat"]


def test_split_is_a_partition():
    _, y, _ = toy_data()
    parts = data.assign_parts(y)
    for fold in range(5):
        train, val, test = data.split_indices(parts, fold)
        assert len(set(train) | set(val) | set(test)) == len(y)
        assert len(train) + len(val) + len(test) == len(y)


def test_each_example_is_tested_once():
    _, y, _ = toy_data()
    parts = data.assign_parts(y)
    tested = np.concatenate([data.split_indices(parts, f)[2] for f in range(5)])
    assert sorted(tested) == list(range(len(y)))


def test_split_is_stratified():
    _, y, _ = toy_data()
    parts = data.assign_parts(y)
    for fold in range(5):
        for part in data.split_indices(parts, fold):
            assert abs(y[part].mean() - y.mean()) < 0.05


def test_numerical_standardized_and_onehot_binary():
    X, y, categorical = toy_data()
    fold = data.make_fold(X, y, categorical, 0)
    train = fold.X_train.numpy()
    assert not np.isnan(train).any() and not np.isnan(fold.X_eval.numpy()).any()
    assert fold.n_features == 5  # num + {a, b, c, !missing!}; const removed
    assert np.allclose(train[:, 0].mean(), 0, atol=1e-5)
    assert np.allclose(train[:, 0].std(), 1, atol=1e-5)
    assert set(np.unique(train[:, 1:])) == {0.0, 1.0}


def test_quantile_transformation_of_the_numerical_columns():
    X, y, categorical = toy_data(1000)
    X["num"] = np.exp(X["num"] * 2)  # long right tail
    standard = data.make_fold(X, y, categorical, 0)
    fold = data.make_fold(X, y, categorical, 0, numeric="quantile")
    train, evaluation = fold.X_train.numpy(), fold.X_eval.numpy()
    assert fold.n_features == standard.n_features == 5
    assert np.array_equal(train[:, 1:], standard.X_train.numpy()[:, 1:])  # one-hot unchanged
    assert abs(np.median(train[:, 0])) < 0.05 and abs(train[:, 0].std() - 1) < 0.1
    assert abs(float(pd.Series(train[:, 0]).skew())) < 0.2  # the tail is gone
    train_idx = data.split_indices(data.assign_parts(y), 0)[0]
    raw = X["num"].iloc[train_idx].fillna(X["num"].iloc[train_idx].median()).to_numpy()
    order = np.argsort(raw, kind="stable")
    assert np.all(np.diff(train[order, 0]) >= -1e-6)  # monotone: the order is kept
    assert np.isfinite(evaluation).all()
    with pytest.raises(ValueError, match="numeric"):
        data.make_fold(X, y, categorical, 0, numeric="log")


@pytest.mark.parametrize("numeric", data.NUMERIC)
def test_evaluation_data_does_not_influence_training_data(numeric):
    X, y, categorical = toy_data()
    _, val, test = data.split_indices(data.assign_parts(y), 0)
    changed = X.copy()
    changed.iloc[np.concatenate([val, test]), 0] = 1e6
    before = data.make_fold(X, y, categorical, 0, numeric=numeric)
    after = data.make_fold(changed, y, categorical, 0, numeric=numeric)
    assert np.array_equal(before.X_train.numpy(), after.X_train.numpy())


def test_final_uses_train_plus_validation():
    X, y, categorical = toy_data()
    _, val, test = data.split_indices(data.assign_parts(y), 2)
    fold = data.make_fold(X, y, categorical, 2, final=True)
    assert len(fold.y_train.numpy()) == len(y) - len(test)
    assert np.array_equal(fold.y_eval.numpy(), y[test])


def test_unknown_category_is_all_zeros():
    fit = pd.DataFrame({"cat": ["a", "b", "a", "b"]})
    new = pd.DataFrame({"cat": ["z"]})
    _, out = data.preprocess(fit, new, ["cat"])
    assert np.array_equal(out, [[0.0, 0.0]])


def test_class_weights():
    weights = data.compute_class_weights(np.array([0, 0, 0, 1]), 2)
    assert np.allclose(weights, [4 / 6, 2.0])


def test_invalid_arguments():
    with pytest.raises(ValueError):
        data.load_fold("unknown", 0)
    with pytest.raises(ValueError):
        data.split_indices(data.assign_parts(np.array([0, 1] * 10)), 5)


def test_saved_splits_roundtrip_and_checks(tmp_path):
    _, y, _ = toy_data()
    with pytest.raises(FileNotFoundError):
        data.load_splits("toy", y, tmp_path)
    parts = data.assign_parts(y)
    data.save_splits("toy", y, parts, tmp_path)
    assert np.array_equal(data.load_splits("toy", y, tmp_path), parts)
    with pytest.raises(ValueError):
        data.load_splits("toy", 1 - y, tmp_path)


def test_load_fold_is_cached_and_returns_copies(monkeypatch):
    X, y, categorical = toy_data()
    calls = []

    def fake_raw(dataset):
        calls.append(dataset)
        return X, y, categorical

    monkeypatch.setattr(data, "load_raw", fake_raw)
    monkeypatch.setattr(data, "load_splits", lambda dataset, labels: data.assign_parts(labels))
    data._cached_fold.cache_clear()
    try:
        first = data.load_fold("credit-g", 0)
        original = first.X_train.numpy().copy()
        first.X_train[0, 0] = 123.0  # in-place change by a careless caller
        second = data.load_fold("credit-g", 0)
        assert len(calls) == 1
        assert np.array_equal(second.X_train.numpy(), original)
    finally:
        data._cached_fold.cache_clear()  # do not leak toy data to other tests


@pytest.mark.parametrize("dataset", data.DATASETS)
def test_fake_fold_matches_interface(dataset):
    fold = data.fake_fold(dataset)
    assert fold.n_features == data.EXPECTED_SHAPES[dataset][1]
    assert fold.n_classes == data.EXPECTED_SHAPES[dataset][2]


@pytest.mark.skipif(os.environ.get("RUN_OPENML_TESTS") != "1", reason="needs network")
@pytest.mark.parametrize("dataset", data.DATASETS)
def test_real_dataset(dataset):
    for final in (False, True):
        fold = data.load_fold(dataset, 0, final)
        assert fold.n_classes == data.EXPECTED_SHAPES[dataset][2]
        assert np.isfinite(fold.X_train.numpy()).all()
        assert np.isfinite(fold.X_eval.numpy()).all()
