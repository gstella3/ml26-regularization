"""Design of the experiments. To change the experiments, edit THIS file only.

results.py stores whatever passes check_run(); it has no knowledge of the design.
"""
from regabl.data import DATASETS, N_FOLDS

# Regularizers (besides L2) and the parameter each one needs, if any.
REGULARIZERS = {"DO": "dropout", "BN": None, "SE": None, "SWA": None, "MU": "mixup_alpha"}
BASE_PARAMS = ("lr", "momentum", "weight_decay", "units")
PARAM_NAMES = BASE_PARAMS + tuple(p for p in REGULARIZERS.values() if p)

PHASE_SEEDS = {
    "search": (100,),
    "rerun": (101, 102, 103),
    "final": (0, 1, 2, 3, 4),
}

# name -> (active regularizers, weight decay rule: "any", "zero" or "positive")
_ALL = frozenset(REGULARIZERS)
CONFIGS = {
    "B0": (frozenset(), "zero"),
    "B1": (frozenset(), "any"),
    **{f"B1+{r}": (frozenset([r]), "any") for r in REGULARIZERS},
    **{f"B0+{r}": (frozenset([r]), "zero") for r in REGULARIZERS},
    "CT": (_ALL, "positive"),
    **{f"CT-{r}": (_ALL - {r}, "positive") for r in REGULARIZERS},
    "CT-L2": (_ALL, "zero"),
}

# These configurations reuse the search runs, with weight_decay = 0, of another one.
SEARCH_FROM = {"B0": "B1", **{f"B0+{r}": f"B1+{r}" for r in REGULARIZERS}}


def check_run(dataset, config, fold, phase, seed, params):
    """Raise ValueError if a run does not belong to the experimental design."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    if fold not in range(N_FOLDS):
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}")
    if seed not in PHASE_SEEDS.get(phase, ()):
        raise ValueError(f"seed {seed} is not valid for phase {phase!r}")
    if set(params) != set(PARAM_NAMES):
        raise ValueError(f"params must have exactly the keys {PARAM_NAMES}")

    active, decay_rule = CONFIGS[config]
    for name in BASE_PARAMS:
        if params[name] is None:
            raise ValueError(f"{name} cannot be None")
    for regularizer, name in REGULARIZERS.items():
        if name and (params[name] is not None) != (regularizer in active):
            expected = "a value" if regularizer in active else "None"
            raise ValueError(f"{name} must be {expected} for config {config}")
    decay = params["weight_decay"]
    if decay_rule == "zero" and decay != 0:
        raise ValueError(f"config {config} requires weight_decay = 0")
    if decay_rule == "positive" and decay <= 0:
        raise ValueError(f"config {config} requires weight_decay > 0")
