"""The design in experiments.py must match the one stated in README.md (section 5)."""
import pytest

from regabl import experiments as exp
from regabl.data import DATASETS, N_FOLDS

# Combinations per configuration, counted by hand: lr 3 values, momentum 0.9 only, weight
# decay 4 (3 positive), units 256 only, layers 2, dropout 2, mixup_alpha 2.
GRID_SIZES = {
    "B1": 24, "B0": 6, "B0+L2": 18,
    "B1+DO": 48, "B1+BN": 24, "B1+SE": 24, "B1+SWA": 24, "B1+MU": 48,
    "B0+DO": 12, "B0+BN": 6, "B0+SE": 6, "B0+SWA": 6, "B0+MU": 12,
    "CT": 72, "CT-DO": 36, "CT-BN": 72, "CT-SE": 72, "CT-SWA": 72, "CT-MU": 36,
    "CT-L2": 24,
}


def frozen(params):
    return tuple(sorted(params.items()))


def total_trainings(search_key):
    """Trainings of the whole design (4 datasets); searches with the same key are trained
    once."""
    after_search = (exp.RERUN_TOP * len(exp.PHASE_SEEDS["rerun"])
                    + len(exp.PHASE_SEEDS["final"]))
    searches = {search_key(config, frozen(params))
                for config in exp.CONFIGS for params in exp.grid(config)}
    return (len(searches) + len(exp.CONFIGS) * after_search) * N_FOLDS * len(DATASETS)


def test_grid_sizes():
    assert {c: len(exp.grid(c)) for c in exp.CONFIGS} == GRID_SIZES


def test_totals():
    reuse = lambda c, p: (exp.SEARCH_FROM.get(c, c), p)  # noqa: E731
    share = lambda c, p: (exp.CONFIGS[c][0] - exp.PREDICTOR_ONLY, p)  # noqa: E731
    # reusing only the searches of SEARCH_FROM (B0 and B0+X from B1 and B1+X):
    # (576 searches + 20 configurations x 14 after the search) x 5 folds x 4 datasets
    assert total_trainings(reuse) == 4 * (576 + 280) * 5 == 17_120
    # also sharing the trainings that differ only in SE and SWA: 384 searches
    assert total_trainings(share) == 4 * (384 + 280) * 5 == 13_280


def test_grid():
    assert exp.GRID == {
        "lr": (0.01, 0.03, 0.1), "momentum": (0.9,), "weight_decay": (0.0, 1e-4, 1e-3, 1e-2),
        "units": (256,), "layers": (6, 2), "numeric": ("standard",),
        "dropout": (0.2, 0.5), "mixup_alpha": (0.2, 1.0)}
    assert list(exp.GRID) == list(exp.PARAM_NAMES)


@pytest.mark.parametrize("config", exp.CONFIGS)
def test_grid_combinations_are_valid_and_distinct(config):
    combos = exp.grid(config)
    assert len({frozen(p) for p in combos}) == len(combos)
    for params in combos:
        for dataset in DATASETS:
            exp.check_run(dataset, config, 0, "search", 100, params)
        assert exp.fits(config, params)


def test_grid_order_is_fixed():
    first, second, last = exp.grid("B1")[0], exp.grid("B1")[1], exp.grid("B1")[-1]
    assert (first["lr"], first["momentum"], first["weight_decay"], first["units"],
            first["layers"]) == (0.01, 0.9, 0.0, 256, 6)
    # the last parameter with more than one value changes first
    assert (second["weight_decay"], second["layers"]) == (0.0, 2)
    assert (last["lr"], last["momentum"], last["weight_decay"], last["units"],
            last["layers"]) == (0.1, 0.9, 1e-2, 256, 2)


def test_weight_decay_rules():
    assert {p["weight_decay"] for p in exp.grid("B0")} == {0.0}
    assert {p["weight_decay"] for p in exp.grid("B0+L2")} == {1e-4, 1e-3, 1e-2}
    assert {p["weight_decay"] for p in exp.grid("CT")} == {1e-4, 1e-3, 1e-2}
    assert {p["weight_decay"] for p in exp.grid("CT-L2")} == {0.0}


@pytest.mark.parametrize("name, value", [
    ("lr", 0.05), ("momentum", 0.5), ("units", 64), ("units", 128), ("dropout", 0.3),
    ("weight_decay", 0.1), ("layers", 4), ("numeric", "quantile")])
def test_values_outside_the_grid_are_rejected(name, value):
    params = dict(exp.grid("B1+DO")[0])
    assert exp.fits("B1+DO", params)
    assert params[name] != value  # the value changes, so only it can be rejected
    assert not exp.fits("B1+DO", {**params, name: value})
    with pytest.raises(ValueError, match="is not in the grid"):
        exp.check_run("cnae-9", "B1+DO", 0, "search", 100, {**params, name: value})


def test_parameter_without_grid_values_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(exp.REGULARIZERS, "CM", "cutmix_alpha")
    monkeypatch.setattr(exp, "PARAM_NAMES", exp.PARAM_NAMES + ("cutmix_alpha",))
    monkeypatch.setitem(exp.CONFIGS, "B1+CM", (frozenset(["CM"]), "any"))
    params = {**exp.grid("B1")[0], "cutmix_alpha": 1.0}
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.check_run("cnae-9", "B1+CM", 0, "search", 100, params)
    assert not exp.fits("B1+CM", params)
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.grid("B1+CM")


@pytest.mark.parametrize("child, parent", exp.SEARCH_FROM.items())
def test_search_reuse_has_the_same_training_and_predictor(child, parent):
    assert exp.CONFIGS[child][0] == exp.CONFIGS[parent][0]
    assert {frozen(p) for p in exp.grid(child)} <= {frozen(p) for p in exp.grid(parent)}


def test_same_training():
    assert exp.same_training("B1", "B1+SE")
    assert exp.same_training("B1", "B0+SWA")
    assert exp.same_training("CT", "CT-SE") and exp.same_training("CT", "CT-SWA")
    assert not exp.same_training("CT", "CT-DO")
    assert not exp.same_training("B1", "B1+BN")
    assert not exp.same_training("B1+MU", "B1")
