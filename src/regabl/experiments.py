"""Design of the experiments. To change the experiments, edit THIS file only.

results.py stores whatever passes check_run(); it has no knowledge of the design.
"""
import itertools

from regabl.data import DATASETS, N_FOLDS

# Regularizers (besides L2) and the parameter each one needs, if any.
REGULARIZERS = {"DO": "dropout", "BN": None, "SE": None, "SWA": None, "MU": "mixup_alpha"}
BASE_PARAMS = ("lr", "momentum", "weight_decay", "units", "layers", "numeric")
PARAM_NAMES = BASE_PARAMS + tuple(p for p in REGULARIZERS.values() if p)

# Values of the grid search. Combinations are listed in this order (PARAM_NAMES,
# then the order of the values): it breaks exact ties in model selection.
GRID = {
    "lr": (0.01, 0.03, 0.1),
    "momentum": (0.5, 0.9),
    "weight_decay": (0.0, 1e-4, 1e-3, 1e-2),
    "units": (64, 256),
    "layers": (6, 2),  # hidden layers; 6 first: exact ties go to the network of the first run
    "numeric": ("standard",),  # transformation of the numerical columns (data.NUMERIC)
    "dropout": (0.2, 0.5),
    "mixup_alpha": (0.2, 1.0),
}

# Grids of single datasets: the values that replace those of GRID, same order rule
# (docs/decisions.md, 08/12). Other datasets use GRID.
DATASET_GRIDS = {
    "credit-g": {"weight_decay": (0.0, 1e-4, 1e-3, 1e-2, 3e-2), "numeric": ("standard", "quantile"),
                 "dropout": (0.1, 0.2, 0.5), "mixup_alpha": (0.1, 0.2, 1.0)},
    "phoneme": {"numeric": ("standard", "quantile"), "dropout": (0.05, 0.1, 0.2),
                "mixup_alpha": (0.05, 0.1, 0.2)},
    # momentum and units fixed: first to cut the search on adult and bank-marketing (45 000
    # examples, docs/decisions.md 09/12), then on mfeat-factors and cnae-9 too, so that
    # the four datasets have the same grid (12/12)
    **{dataset: {"momentum": (0.9,), "units": (256,)}
       for dataset in ("mfeat-factors", "cnae-9", "adult", "bank-marketing")},
}

# Combinations left out of the grid of a dataset: none has all the values of an entry.
EXCLUDED = {dataset: ({"lr": 0.1, "momentum": 0.9},) for dataset in ("credit-g", "phoneme")}

# Value of a parameter in the rows saved before it existed: the runs at commit 2445aa7
# standardized the numerical columns, and those before the layers parameter had 6
# hidden layers (docs/decisions.md, 08/12).
PARAM_DEFAULTS = {"numeric": "standard", "layers": 6}

PHASE_SEEDS = {
    "search": (100,),
    "rerun": (101, 102, 103),
    "final": (0, 1, 2, 3, 4),
}
RERUN_TOP = 3  # best search combinations trained again with the rerun seeds

# name -> (active regularizers, weight decay rule: "any", "zero" or "positive")
_ALL = frozenset(REGULARIZERS)
CONFIGS = {
    "B0": (frozenset(), "zero"),
    "B0+L2": (frozenset(), "positive"),
    "B1": (frozenset(), "any"),
    **{f"B1+{r}": (frozenset([r]), "any") for r in REGULARIZERS},
    **{f"B0+{r}": (frozenset([r]), "zero") for r in REGULARIZERS},
    "CT": (_ALL, "positive"),
    **{f"CT-{r}": (_ALL - {r}, "positive") for r in REGULARIZERS},
    "CT-L2": (_ALL, "zero"),
}
_DECAY_RULES = {"any": lambda d: True, "zero": lambda d: d == 0, "positive": lambda d: d > 0}

# These configurations reuse the search runs of another one: same training and same
# predictor, so the rows are identical; only the parameters allowed by the child's
# grid are taken.
SEARCH_FROM = {"B0": "B1", "B0+L2": "B1", **{f"B0+{r}": f"B1+{r}" for r in REGULARIZERS}}

# SE and SWA only take copies of the weights at the end of the cycles: they change the
# predictor, not the training.
PREDICTOR_ONLY = frozenset({"SE", "SWA"})


def _param_owner():
    """Parameter name -> regularizer that uses it."""
    return {param: reg for reg, param in REGULARIZERS.items() if param}


def _grid_values(name, dataset=None):
    """Values of one parameter on `dataset`; a clear error if the design forgot them."""
    values = {**GRID, **DATASET_GRIDS.get(dataset, {})}
    if name not in values:
        raise ValueError(f"parameter {name!r} has no values in GRID")
    return values[name]


def _excluded(params, dataset):
    """True if `params` has all the values of an entry of EXCLUDED for `dataset`."""
    return any(all(params[name] == value for name, value in entry.items())
               for entry in EXCLUDED.get(dataset, ()))


def _check_params(config, params, dataset=None):
    """Raise ValueError if `params` is not a combination of the grid of `config`.

    `dataset` picks its grid (DATASET_GRIDS, EXCLUDED); None means GRID.
    """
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
    for name in PARAM_NAMES:
        values = _grid_values(name, dataset)
        if params[name] is not None and params[name] not in values:
            raise ValueError(f"{name} = {params[name]} is not in the grid {values}")
    if _excluded(params, dataset):
        raise ValueError(f"{params} is excluded from the grid of {dataset}")
    decay = params["weight_decay"]
    if decay_rule == "zero" and decay != 0:
        raise ValueError(f"config {config} requires weight_decay = 0")
    if decay_rule == "positive" and decay <= 0:
        raise ValueError(f"config {config} requires weight_decay > 0")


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
    _check_params(config, params, dataset)


def fits(config, params, dataset=None):
    """True if `params` is one of the combinations searched for `config` on `dataset`."""
    try:
        _check_params(config, params, dataset)
    except ValueError:
        return False
    return True


def grid(config, dataset=None):
    """All parameter combinations searched for `config` on `dataset`, in the fixed order.

    `dataset` picks its grid (DATASET_GRIDS, EXCLUDED); None means GRID.
    """
    active, decay_rule = CONFIGS[config]
    owner = _param_owner()
    choices = []
    for name in PARAM_NAMES:
        if name == "weight_decay":
            values = [d for d in _grid_values(name, dataset) if _DECAY_RULES[decay_rule](d)]
        elif name in owner and owner[name] not in active:
            values = [None]
        else:
            values = list(_grid_values(name, dataset))
        choices.append(values)
    combos = (dict(zip(PARAM_NAMES, combo)) for combo in itertools.product(*choices))
    return [params for params in combos if not _excluded(params, dataset)]


def same_training(config_a, config_b):
    """True if the two configurations train in the same way.

    They may differ only in SE and SWA, that is in the predictor. A run of one with
    given parameters and seed is then also a run of the other, if the parameters
    belong to both grids: one training can write the rows of both.
    """
    return CONFIGS[config_a][0] - PREDICTOR_ONLY == CONFIGS[config_b][0] - PREDICTOR_ONLY
