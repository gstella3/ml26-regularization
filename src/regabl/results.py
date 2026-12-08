"""Writing and reading experiment results as JSON Lines.

One file per (dataset, config, fold), one line per run:
    <root>/raw/<dataset>/<config>/fold<k>.jsonl      metrics
    <root>/curves/<dataset>/<config>/fold<k>.jsonl   learning curves

Which datasets, configurations, seeds and parameters exist is defined in
experiments.py; this module only handles files and metrics. The XGBoost rows
(configuration "XGB") have the same format and are built by xgb.py.

Public interface:
    make_record(), append_record(), done_keys(), run_key()      training code
    load_selection_rows(), load_all(), read_records()           analysis code
    append_curve(), read_curves()

Only one process at a time may write to a given file.
"""
import json
import math
import os
import subprocess
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd

from regabl import experiments as exp

SCHEMA = 1
CURVE_KEYS = ("train_loss", "train_bacc", "val_loss", "val_bacc")  # usual curves
CURVE_DIGITS = 4  # significant digits: curves are only plotted, files stay small
ID_COLUMNS = ("dataset", "config", "fold", "phase", "seed")
INFO_COLUMNS = ("seconds", "commit", "device", "torch", "xgboost")  # one of the last two


def _number(value):
    """Plain float, or None if not finite (JSON has no NaN or infinity)."""
    value = float(value)
    return value if math.isfinite(value) else None


def plain(value):
    """Turn NumPy or torch scalars into Python values."""
    return value.item() if hasattr(value, "item") else value


def check_metrics(name, metrics, required):
    if not required:
        if metrics is not None:
            raise ValueError(f"{name} metrics must be None in this phase")
        return None
    if metrics is None or not {"bacc", "loss"} <= set(metrics):
        raise ValueError(f"{name} metrics must contain 'bacc' and 'loss'")
    bacc = _number(metrics["bacc"])
    if bacc is None and _number(metrics["loss"]) is not None:
        raise ValueError(f"{name} bacc is not finite: allowed only for a diverged run "
                         "(non-finite loss)")
    if bacc is not None and not 0.0 <= bacc <= 1.0:
        raise ValueError(f"{name} bacc must be a fraction in [0, 1]")
    return {key: _number(value) for key, value in metrics.items()}


@lru_cache(maxsize=None)
def get_commit(root=None):
    """Short hash of the code version, with '-dirty' if there are local changes.

    Untracked files count as changes (files written by the runs are in .gitignore).
    Returns 'unknown' without Git (for example in a copy of the code without .git).
    `root`: the repository; default, the one of this package.
    """
    root = Path(__file__).resolve().parents[2] if root is None else Path(root)

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + "-dirty" if dirty else commit


def make_record(dataset, config, fold, phase, seed, params, train,
                val=None, test=None, *, seconds, device, commit=None, torch_version=None):
    """Build a validated record for one run. Raises ValueError if inconsistent.

    search / rerun: `train` and `val`. final: `train` (on train+val) and `test`.
    Each is a dict with at least "bacc" (fraction) and "loss".
    `torch_version` defaults to the installed PyTorch.
    """
    if torch_version is None:
        import torch  # only for its version
        torch_version = torch.__version__
    params = {name: plain(value) for name, value in params.items()}
    exp.check_run(dataset, config, fold, phase, seed, params)
    final = phase == "final"
    return {
        "schema": SCHEMA,
        "dataset": dataset,
        "config": config,
        "fold": int(fold),
        "phase": phase,
        "seed": int(seed),
        "params": params,
        "train": check_metrics("train", train, True),
        "val": check_metrics("val", val, not final),
        "test": check_metrics("test", test, final),
        "seconds": float(seconds),
        "commit": get_commit() if commit is None else str(commit),
        "device": str(device),
        "torch": str(torch_version),
    }


def run_key(phase, seed, params):
    """Identifier of a run inside one (dataset, config, fold) file.

    Unused (None) parameters are ignored, so adding a new parameter to the design
    does not change the key of the runs already saved.
    """
    used = tuple(sorted((k, v) for k, v in params.items() if v is not None))
    return (phase, int(seed), used)


def result_path(root, dataset, config, fold, kind="raw"):
    return Path(root) / kind / dataset / config / f"fold{int(fold)}.jsonl"


def _append_line(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, allow_nan=False) + "\n"
    # If a previous process died while writing, do not glue to the partial line.
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                line = "\n" + line
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _with_defaults(row):
    """An MLP row saved before a parameter existed gets experiments.PARAM_DEFAULTS."""
    if row.get("config") in exp.CONFIGS:
        missing = {k: v for k, v in exp.PARAM_DEFAULTS.items() if k not in row["params"]}
        if missing:
            row["params"] = {**row["params"], **missing}
    return row


def read_records(path):
    """Rows of a file; a later line replaces an earlier one with the same key.

    Parameters missing from an MLP row get their value from experiments.PARAM_DEFAULTS.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = _with_defaults(json.loads(line))
                key = run_key(row["phase"], row["seed"], row["params"])
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                warnings.warn(f"{path}: skipping invalid line {number}")
                continue
            rows[key] = row
    return list(rows.values())


def append_record(root, record):
    """Append a record built with make_record() to its file. Returns the path."""
    path = result_path(root, record["dataset"], record["config"], record["fold"])
    _append_line(path, record)
    return path


def done_keys(root, dataset, config, fold):
    """Keys of the runs already saved: use it to skip them when resuming."""
    rows = read_records(result_path(root, dataset, config, fold))
    return {run_key(r["phase"], r["seed"], r["params"]) for r in rows}


def load_selection_rows(root, dataset, config, fold):
    """search and rerun records of one configuration, for model selection.

    Configurations listed in experiments.SEARCH_FROM also get the search runs of
    their parent whose parameters belong to their own grid. Test results are never
    returned.
    """
    rows = []
    parent = exp.SEARCH_FROM.get(config)
    if parent:
        for row in read_records(result_path(root, dataset, parent, fold)):
            if row["phase"] == "search" and exp.fits(config, row["params"], dataset):
                rows.append({**row, "config": config})
    rows += read_records(result_path(root, dataset, config, fold))
    unique = {run_key(r["phase"], r["seed"], r["params"]): r
              for r in rows if r["phase"] in ("search", "rerun")}
    return list(unique.values())


def load_all(root):
    """All records under <root>/raw as a flat table (one row per run), MLP and XGB.

    Parameter and metric columns are those found in the files: a parameter of one
    model is empty (NaN) in the rows of the other.
    """
    flat = []
    for path in sorted(Path(root).glob("raw/*/*/fold*.jsonl")):
        for row in read_records(path):
            item = {name: row[name] for name in ID_COLUMNS}
            item.update({name: row.get(name) for name in INFO_COLUMNS})  # MLP or XGB row
            item.update(row["params"])
            for split in ("train", "val", "test"):
                for metric, value in (row[split] or {}).items():
                    item[f"{split}_{metric}"] = value
            flat.append(item)
    table = pd.DataFrame(flat)
    # Always provide the standard columns, even if no run has them yet.
    for column in [*ID_COLUMNS, *INFO_COLUMNS,
                   *(f"{s}_{m}" for s in ("train", "val", "test")
                     for m in ("bacc", "loss"))]:
        if column not in table:
            table[column] = None
    return table


def append_curve(root, record, history):
    """Save the per-epoch values of a search or rerun run.

    `history` maps a name (usually those in CURVE_KEYS) to a list of values;
    all lists must have the same length. Values keep CURVE_DIGITS significant digits,
    so that small losses are not rounded to zero.
    """
    if record["phase"] == "final":
        raise ValueError("curves are saved only for search and rerun")
    if not history or len({len(values) for values in history.values()}) != 1:
        raise ValueError("history needs at least one curve, all of the same length")
    row = {k: record[k] for k in
           ("schema", *ID_COLUMNS, "params", "commit")}
    for name, values in history.items():
        if name in row:
            raise ValueError(f"reserved curve name {name!r}")
        numbers = (_number(v) for v in values)
        row[name] = [None if v is None else float(f"{v:.{CURVE_DIGITS}g}") for v in numbers]
    path = result_path(root, row["dataset"], row["config"], row["fold"], kind="curves")
    _append_line(path, row)
    return path


def read_curves(root, dataset, config, fold):
    return read_records(result_path(root, dataset, config, fold, kind="curves"))
