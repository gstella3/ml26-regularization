"""The design in experiments.py must match docs/proposal.md (section "Esperimenti")."""
import pytest

from regabl import experiments as exp
from regabl.data import DATASETS, N_FOLDS

# Combinations per configuration, as in the table of the proposal.
PROPOSAL_GRID_SIZES = {
    "B1": 48, "B0": 12, "B0+L2": 36,
    "B1+DO": 96, "B1+BN": 48, "B1+SE": 48, "B1+SWA": 48, "B1+MU": 96,
    "B0+DO": 24, "B0+BN": 12, "B0+SE": 12, "B0+SWA": 12, "B0+MU": 24,
    "CT": 144, "CT-DO": 72, "CT-BN": 144, "CT-SE": 144, "CT-SWA": 144, "CT-MU": 72,
    "CT-L2": 48,
}


def frozen(params):
    return tuple(sorted(params.items()))


def total_trainings(search_key):
    """Trainings of the whole design; searches with the same key are trained once."""
    searches = {search_key(config, frozen(params))
                for config in exp.CONFIGS for params in exp.grid(config)}
    after_search = (exp.RERUN_TOP * len(exp.PHASE_SEEDS["rerun"])
                    + len(exp.PHASE_SEEDS["final"]))
    per_fold = len(searches) + len(exp.CONFIGS) * after_search
    return per_fold * len(DATASETS) * N_FOLDS


def test_grid_sizes_match_the_proposal():
    assert {c: len(exp.grid(c)) for c in exp.CONFIGS} == PROPOSAL_GRID_SIZES


def test_totals_match_the_proposal():
    # reusing only the searches of SEARCH_FROM (B0 and B0+X from B1 and B1+X)
    assert total_trainings(lambda c, p: (exp.SEARCH_FROM.get(c, c), p)) == 28_640
    # also sharing the trainings that differ only in SE and SWA
    assert total_trainings(lambda c, p: (exp.CONFIGS[c][0] - exp.PREDICTOR_ONLY, p)) == 20_960


@pytest.mark.parametrize("config", exp.CONFIGS)
def test_grid_combinations_are_valid_and_distinct(config):
    combos = exp.grid(config)
    assert len({frozen(p) for p in combos}) == len(combos)
    for params in combos:
        exp.check_run("credit-g", config, 0, "search", 100, params)
        assert exp.fits(config, params)


def test_grid_order_is_fixed():
    first, second, last = exp.grid("B1")[0], exp.grid("B1")[1], exp.grid("B1")[-1]
    assert (first["lr"], first["momentum"], first["weight_decay"], first["units"]) == (
        0.01, 0.5, 0.0, 64)
    assert second["units"] == 256  # the last parameter changes first
    assert (last["lr"], last["momentum"], last["weight_decay"], last["units"]) == (
        0.1, 0.9, 1e-2, 256)


def test_weight_decay_rules():
    assert {p["weight_decay"] for p in exp.grid("B0")} == {0.0}
    assert {p["weight_decay"] for p in exp.grid("B0+L2")} == {1e-4, 1e-3, 1e-2}
    assert {p["weight_decay"] for p in exp.grid("CT")} == {1e-4, 1e-3, 1e-2}
    assert {p["weight_decay"] for p in exp.grid("CT-L2")} == {0.0}


def test_values_outside_the_grid_are_rejected():
    params = dict(exp.grid("B1+DO")[0])
    assert exp.fits("B1+DO", params)
    for name, value in (("lr", 0.05), ("units", 128), ("dropout", 0.3), ("weight_decay", 0.1)):
        assert not exp.fits("B1+DO", {**params, name: value})
        with pytest.raises(ValueError):
            exp.check_run("credit-g", "B1+DO", 0, "search", 100, {**params, name: value})


def test_parameter_without_grid_values_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(exp.REGULARIZERS, "CM", "cutmix_alpha")
    monkeypatch.setattr(exp, "PARAM_NAMES", exp.PARAM_NAMES + ("cutmix_alpha",))
    monkeypatch.setitem(exp.CONFIGS, "B1+CM", (frozenset(["CM"]), "any"))
    params = {**exp.grid("B1")[0], "cutmix_alpha": 1.0}
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.check_run("credit-g", "B1+CM", 0, "search", 100, params)
    assert not exp.fits("B1+CM", params)
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.grid("B1+CM")


@pytest.mark.parametrize("child, parent", exp.SEARCH_FROM.items())
def test_search_reuse_has_the_same_training_and_predictor(child, parent):
    assert exp.CONFIGS[child][0] == exp.CONFIGS[parent][0]
    parent_grid = {frozen(p) for p in exp.grid(parent)}
    assert {frozen(p) for p in exp.grid(child)} <= parent_grid


def test_same_training():
    assert exp.same_training("B1", "B1+SE")
    assert exp.same_training("B1", "B0+SWA")
    assert exp.same_training("CT", "CT-SE") and exp.same_training("CT", "CT-SWA")
    assert not exp.same_training("CT", "CT-DO")
    assert not exp.same_training("B1", "B1+BN")
    assert not exp.same_training("B1+MU", "B1")
