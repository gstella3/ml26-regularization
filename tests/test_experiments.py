"""The design in experiments.py must match docs/proposal.md (section "Esperimenti")."""
import pytest

from regabl import experiments as exp
from regabl.data import DATASETS, N_FOLDS

# Combinations per configuration, as in the table of the proposal (6 hidden layers; the
# grid now also has 2 layers, docs/decisions.md 08/12: twice as many).
PROPOSAL_GRID_SIZES = {
    "B1": 48, "B0": 12, "B0+L2": 36,
    "B1+DO": 96, "B1+BN": 48, "B1+SE": 48, "B1+SWA": 48, "B1+MU": 96,
    "B0+DO": 24, "B0+BN": 12, "B0+SE": 12, "B0+SWA": 12, "B0+MU": 24,
    "CT": 144, "CT-DO": 72, "CT-BN": 144, "CT-SE": 144, "CT-SWA": 144, "CT-MU": 72,
    "CT-L2": 48,
}

# Combinations on every dataset (docs/decisions.md, 09/12 and 12/12), counted by hand:
# lr 3 values, momentum 0.9 only, weight decay 4 (3 positive), units 256 only, layers 2,
# dropout 2, mixup_alpha 2.
FIXED_GRID_SIZES = {
    "B1": 24, "B0": 6, "B0+L2": 18,
    "B1+DO": 48, "B1+BN": 24, "B1+SE": 24, "B1+SWA": 24, "B1+MU": 48,
    "B0+DO": 12, "B0+BN": 6, "B0+SE": 6, "B0+SWA": 6, "B0+MU": 12,
    "CT": 72, "CT-DO": 36, "CT-BN": 72, "CT-SE": 72, "CT-SWA": 72, "CT-MU": 36,
    "CT-L2": 24,
}


def frozen(params):
    return tuple(sorted(params.items()))


def total_trainings(search_key, datasets=None):
    """Trainings of the whole design; searches with the same key are trained once.

    datasets=None: GRID on 4 datasets, as in the proposal.
    """
    after_search = (exp.RERUN_TOP * len(exp.PHASE_SEEDS["rerun"])
                    + len(exp.PHASE_SEEDS["final"]))
    total = 0
    for dataset in datasets or [None] * 4:
        searches = {search_key(config, frozen(params))
                    for config in exp.CONFIGS for params in exp.grid(config, dataset)}
        total += (len(searches) + len(exp.CONFIGS) * after_search) * N_FOLDS
    return total


def test_grid_sizes_match_the_proposal():
    assert {c: len(exp.grid(c)) for c in exp.CONFIGS} == {
        c: 2 * n for c, n in PROPOSAL_GRID_SIZES.items()}
    for dataset in DATASETS:
        assert {c: len(exp.grid(c, dataset)) for c in exp.CONFIGS} == FIXED_GRID_SIZES


def test_totals_match_the_proposal():
    reuse = lambda c, p: (exp.SEARCH_FROM.get(c, c), p)  # noqa: E731
    share = lambda c, p: (exp.CONFIGS[c][0] - exp.PREDICTOR_ONLY, p)  # noqa: E731
    # reusing only the searches of SEARCH_FROM (B0 and B0+X from B1 and B1+X)
    # proposal (6 layers): 28_640 and 20_960; with layers 6 or 2 twice the searches,
    # (1152 or 768 searches x 2 + 20 x 14 after the search) x 5 folds x 4 datasets
    assert total_trainings(reuse) == (2 * 1152 + 280) * 5 * 4 == 51_680
    # also sharing the trainings that differ only in SE and SWA
    assert total_trainings(share) == (2 * 768 + 280) * 5 * 4 == 36_320
    # the grid of the datasets, momentum and units fixed (docs/decisions.md, 09/12 and
    # 12/12): 576 or 384 searches each
    assert total_trainings(reuse, DATASETS) == 4 * (576 + 280) * 5 == 17_120
    assert total_trainings(share, DATASETS) == 4 * (384 + 280) * 5 == 13_280


def test_dataset_grids():
    assert set(exp.DATASET_GRIDS) == set(DATASETS)
    assert exp.EXCLUDED == {}
    assert exp.GRID["numeric"] == ("standard",)  # as in the first run
    for dataset, grid in exp.DATASET_GRIDS.items():
        assert set(grid) <= set(exp.PARAM_NAMES)
        assert all(list(v) == sorted(v) for name, v in grid.items()
                   if name not in ("numeric", "layers"))
        # exact ties go to the first run's choice
        assert grid.get("numeric", ("standard",))[0] == "standard"
        assert grid.get("layers", (6,))[0] == 6
        assert all(set(entry) <= set(exp.PARAM_NAMES)
                   for entry in exp.EXCLUDED.get(dataset, ()))
    for dataset in DATASETS:
        assert exp.DATASET_GRIDS[dataset] == {"momentum": (0.9,), "units": (256,)}
    assert exp.GRID["layers"] == (6, 2)
    assert exp.PARAM_DEFAULTS["layers"] == 6  # rows saved before the parameter existed


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("config", exp.CONFIGS)
def test_grid_combinations_are_valid_and_distinct(config, dataset):
    combos = exp.grid(config, dataset)
    assert len({frozen(p) for p in combos}) == len(combos)
    for params in combos:
        exp.check_run(dataset, config, 0, "search", 100, params)
        assert exp.fits(config, params, dataset)
    pairs = {(p["lr"], p["momentum"]) for p in combos}
    assert (0.1, 0.9) in pairs  # no combination excluded


def test_grid_order_is_fixed():
    first, second, last = exp.grid("B1")[0], exp.grid("B1")[1], exp.grid("B1")[-1]
    assert (first["lr"], first["momentum"], first["weight_decay"], first["units"],
            first["layers"]) == (0.01, 0.5, 0.0, 64, 6)
    # the last parameter with more than one value changes first
    assert (second["units"], second["layers"]) == (64, 2)
    assert (last["lr"], last["momentum"], last["weight_decay"], last["units"],
            last["layers"]) == (0.1, 0.9, 1e-2, 256, 2)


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
            exp.check_run("cnae-9", "B1+DO", 0, "search", 100, {**params, name: value})


def test_values_of_the_dataset_grids(monkeypatch):
    params = dict(exp.grid("B1+DO", "cnae-9")[0])
    fast = {**params, "lr": 0.1, "momentum": 0.9}
    assert exp.fits("B1+DO", fast, "cnae-9") and exp.fits("B1+DO", fast)
    for name, value in (("momentum", 0.5), ("units", 64)):  # in GRID, fixed on cnae-9
        assert exp.fits("B1+DO", {**params, name: value})
        assert not exp.fits("B1+DO", {**params, name: value}, "cnae-9")
    # a combination left out of the grid of a dataset (EXCLUDED, empty at present)
    monkeypatch.setitem(exp.EXCLUDED, "cnae-9", ({"lr": 0.1, "momentum": 0.9},))
    assert not exp.fits("B1+DO", fast, "cnae-9") and exp.fits("B1+DO", fast, "adult")
    with pytest.raises(ValueError, match="excluded"):
        exp.check_run("cnae-9", "B1+DO", 0, "search", 100, fast)


def test_parameter_without_grid_values_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(exp.REGULARIZERS, "CM", "cutmix_alpha")
    monkeypatch.setattr(exp, "PARAM_NAMES", exp.PARAM_NAMES + ("cutmix_alpha",))
    monkeypatch.setitem(exp.CONFIGS, "B1+CM", (frozenset(["CM"]), "any"))
    params = {**exp.grid("B1", "cnae-9")[0], "cutmix_alpha": 1.0}
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.check_run("cnae-9", "B1+CM", 0, "search", 100, params)
    assert not exp.fits("B1+CM", params)
    with pytest.raises(ValueError, match="no values in GRID"):
        exp.grid("B1+CM")


@pytest.mark.parametrize("child, parent", exp.SEARCH_FROM.items())
def test_search_reuse_has_the_same_training_and_predictor(child, parent):
    assert exp.CONFIGS[child][0] == exp.CONFIGS[parent][0]
    for dataset in (None, *DATASETS):
        parent_grid = {frozen(p) for p in exp.grid(parent, dataset)}
        assert {frozen(p) for p in exp.grid(child, dataset)} <= parent_grid


def test_same_training():
    assert exp.same_training("B1", "B1+SE")
    assert exp.same_training("B1", "B0+SWA")
    assert exp.same_training("CT", "CT-SE") and exp.same_training("CT", "CT-SWA")
    assert not exp.same_training("CT", "CT-DO")
    assert not exp.same_training("B1", "B1+BN")
    assert not exp.same_training("B1+MU", "B1")
