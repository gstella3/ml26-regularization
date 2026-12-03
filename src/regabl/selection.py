"""Choice of hyperparameters from validation results (model selection).

Used by the search code (which runs to repeat) and by the analysis (which
combination won). Only rows of phases search and rerun are ever used, so the test
set cannot influence the choice.
"""
import math
from collections import defaultdict


def params_key(params):
    """Hashable identifier of a hyperparameter combination (None values ignored)."""
    return tuple(sorted((k, v) for k, v in params.items() if v is not None))


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[params_key(row["params"])].append(row)
    return groups


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _rank(rows):
    """Mean validation bacc (higher is better), then mean validation loss (lower)."""
    bacc = _mean([r["val"]["bacc"] for r in rows])
    losses = [r["val"]["loss"] for r in rows]
    loss = math.inf if any(v is None for v in losses) else _mean(losses)
    return bacc, loss


def top_k(rows, k=3):
    """The k best combinations among the search runs, as parameter dicts."""
    groups = _groups([r for r in rows if r["phase"] == "search"])
    ranked = sorted(groups.items(),
                    key=lambda item: (-_rank(item[1])[0], _rank(item[1])[1], str(item[0])))
    return [dict(group[0]["params"]) for _, group in ranked[:k]]


def winner(rows):
    """Best combination among those that have rerun runs.

    Its mean is over all its search and rerun runs (4 seeds). Returns a dict with
    `params`, validation and training means, and the number of runs used.
    """
    groups = {key: group for key, group in _groups(rows).items()
              if any(r["phase"] == "rerun" for r in group)}
    if not groups:
        raise ValueError("no combination has rerun runs")
    key = min(groups, key=lambda k: (-_rank(groups[k])[0], _rank(groups[k])[1], str(k)))
    group = groups[key]
    val_bacc, val_loss = _rank(group)
    return {
        "params": dict(group[0]["params"]),
        "val_bacc": val_bacc,
        "val_loss": None if math.isinf(val_loss) else val_loss,
        "train_bacc": _mean([r["train"]["bacc"] for r in group]),
        "train_loss": _mean([r["train"]["loss"] for r in group]),
        "n_runs": len(group),
        "key": key,
    }
