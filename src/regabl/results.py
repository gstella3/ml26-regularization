"""Writing and reading experiment results as JSON Lines.

One file per (dataset, config, fold), one line per run:
    <root>/raw/<dataset>/<config>/fold<k>.jsonl      metrics
    <root>/curves/<dataset>/<config>/fold<k>.jsonl   learning curves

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

from regabl.data import DATASETS, N_FOLDS

SCHEMA = 1

CONFIGS = (
    "B0", "B1",
    "B1+DO", "B1+BN", "B1+SE", "B1+SWA", "B1+MU",
    "B0+DO", "B0+BN", "B0+SE", "B0+SWA", "B0+MU",
    "CT", "CT-DO", "CT-BN", "CT-SE", "CT-SWA", "CT-MU", "CT-L2",
)
REGULARIZERS = ("DO", "BN", "SE", "SWA", "MU")
PHASE_SEEDS = {
    "search": (100,),
    "rerun": (101, 102, 103),
    "final": (0, 1, 2, 3, 4),
}
# Parameters that identify a run. BN, SE and SWA have none: the config implies them.
PARAM_KEYS = ("lr", "momentum", "weight_decay", "units", "dropout", "mixup_alpha")
CURVE_KEYS = ("train_loss", "train_bacc", "val_loss", "val_bacc")


def config_regularizers(config):
    """Regularizers (other than L2) that are switched on in a configuration."""
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    if config.startswith("CT"):
        removed = config[3:]  # "" for the full cocktail
        return frozenset(r for r in REGULARIZERS if r != removed)
    _, _, added = config.partition("+")
    return frozenset([added]) if added else frozenset()


def _check_params(config, params):
    if set(params) != set(PARAM_KEYS):
        raise ValueError(f"params must have exactly the keys {PARAM_KEYS}")
    active = config_regularizers(config)
    for name in ("lr", "momentum", "weight_decay", "units"):
        if params[name] is None:
            raise ValueError(f"{name} cannot be None")
    for name, tag in (("dropout", "DO"), ("mixup_alpha", "MU")):
        if (params[name] is not None) != (tag in active):
            expected = "a value" if tag in active else "None"
            raise ValueError(f"{name} must be {expected} for config {config}")
    decay = params["weight_decay"]
    if (config.startswith("B0") or config == "CT-L2") and decay != 0:
        raise ValueError(f"config {config} requires weight_decay = 0")
    if config.startswith("CT") and config != "CT-L2" and decay <= 0:
        raise ValueError(f"config {config} requires weight_decay > 0")
    return {
        name: None if params[name] is None
        else int(params[name]) if name == "units"
        else float(params[name])
        for name in PARAM_KEYS
    }


def _check_metrics(name, metrics, required):
    if not required:
        if metrics is not None:
            raise ValueError(f"{name} metrics must be None in this phase")
        return None
    if metrics is None or set(metrics) != {"bacc", "loss"}:
        raise ValueError(f"{name} metrics must be a dict with 'bacc' and 'loss'")
    bacc = float(metrics["bacc"])
    if not 0.0 <= bacc <= 1.0:
        raise ValueError(f"{name} bacc must be a fraction in [0, 1], got {bacc}")
    loss = float(metrics["loss"])
    # A diverged run can have a NaN or infinite loss; JSON has no such values.
    return {"bacc": bacc, "loss": loss if math.isfinite(loss) else None}


def _check_location(dataset, config, fold):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    if fold not in range(N_FOLDS):
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}")


@lru_cache(maxsize=None)
def get_commit():
    """Short hash of the code version, with '-dirty' if there are local changes."""
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + "-dirty" if dirty else commit


def make_record(dataset, config, fold, phase, seed, params, train,
                val=None, test=None, *, seconds, device, commit=None):
    """Build a validated record for one run. Raises ValueError if inconsistent.

    search / rerun: `train` and `val`. final: `train` (on train+val) and `test`.
    Each is a dict {"bacc": fraction, "loss": weighted cross-entropy}.
    """
    _check_location(dataset, config, fold)
    if phase not in PHASE_SEEDS:
        raise ValueError(f"unknown phase {phase!r}")
    if seed not in PHASE_SEEDS[phase]:
        raise ValueError(f"seed for phase {phase} must be in {PHASE_SEEDS[phase]}")
    final = phase == "final"
    return {
        "schema": SCHEMA,
        "dataset": dataset,
        "config": config,
        "fold": int(fold),
        "phase": phase,
        "seed": int(seed),
        "params": _check_params(config, params),
        "train": _check_metrics("train", train, True),
        "val": _check_metrics("val", val, not final),
        "test": _check_metrics("test", test, final),
        "seconds": float(seconds),
        "commit": get_commit() if commit is None else str(commit),
        "device": str(device),
    }


def run_key(phase, seed, params):
    """Identifier of a run inside one (dataset, config, fold) file."""
    return (phase, int(seed)) + tuple(params[name] for name in PARAM_KEYS)


def result_path(root, dataset, config, fold, kind="raw"):
    _check_location(dataset, config, fold)
    return Path(root) / kind / dataset / config / f"fold{fold}.jsonl"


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


def _read_lines(path):
    """Parsed lines of a file; later lines replace earlier ones with the same key."""
    path = Path(path)
    if not path.exists():
        return []
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = run_key(row["phase"], row["seed"], row["params"])
            except (json.JSONDecodeError, KeyError, TypeError):
                warnings.warn(f"{path}: skipping invalid line {number}")
                continue
            rows[key] = row
    return list(rows.values())


def append_record(root, record):
    """Append a record built with make_record() to its file. Returns the path."""
    path = result_path(root, record["dataset"], record["config"], record["fold"])
    _append_line(path, record)
    return path


def read_records(path):
    return _read_lines(path)


def done_keys(root, dataset, config, fold):
    """Keys of the runs already saved: use it to skip them when resuming."""
    rows = read_records(result_path(root, dataset, config, fold))
    return {run_key(r["phase"], r["seed"], r["params"]) for r in rows}


def load_selection_rows(root, dataset, config, fold):
    """search and rerun records of one configuration, for model selection.

    B0 and B0+X reuse the search runs of B1 and B1+X that have weight_decay = 0.
    Their rerun records are their own. Test results are never returned.
    """
    rows = {}
    if config.startswith("B0"):
        parent = "B1" + config[2:]
        for row in read_records(result_path(root, dataset, parent, fold)):
            if row["phase"] == "search" and row["params"]["weight_decay"] == 0:
                rows[run_key("search", row["seed"], row["params"])] = {
                    **row, "config": config}
    for row in read_records(result_path(root, dataset, config, fold)):
        if row["phase"] in ("search", "rerun"):
            rows[run_key(row["phase"], row["seed"], row["params"])] = row
    return list(rows.values())


def load_all(root):
    """All records under <root>/raw as a flat table (one row per run)."""
    flat = []
    for path in sorted(Path(root).glob("raw/*/*/fold*.jsonl")):
        for row in read_records(path):
            item = {k: row[k] for k in ("dataset", "config", "fold", "phase", "seed")}
            item.update(row["params"])
            for split in ("train", "val", "test"):
                metrics = row[split] or {}
                item[f"{split}_bacc"] = metrics.get("bacc")
                item[f"{split}_loss"] = metrics.get("loss")
            item.update({k: row[k] for k in ("seconds", "commit", "device")})
            flat.append(item)
    columns = ["dataset", "config", "fold", "phase", "seed", *PARAM_KEYS,
               *(f"{s}_{m}" for s in ("train", "val", "test") for m in ("bacc", "loss")),
               "seconds", "commit", "device"]
    return pd.DataFrame(flat, columns=columns)


def append_curve(root, record, history):
    """Save the per-epoch values of a search or rerun run (use for B1 and CT).

    `history` has one list per key in CURVE_KEYS, all of the same length.
    """
    if record["phase"] == "final":
        raise ValueError("curves are saved only for search and rerun")
    if set(history) != set(CURVE_KEYS):
        raise ValueError(f"history must have exactly the keys {CURVE_KEYS}")
    if len({len(values) for values in history.values()}) != 1:
        raise ValueError("all curves must have the same length")
    row = {k: record[k] for k in
           ("schema", "dataset", "config", "fold", "phase", "seed", "params", "commit")}
    for name in CURVE_KEYS:
        values = [float(v) for v in history[name]]
        row[name] = [v if math.isfinite(v) else None for v in values]
    path = result_path(root, row["dataset"], row["config"], row["fold"], kind="curves")
    _append_line(path, row)
    return path


def read_curves(root, dataset, config, fold):
    return _read_lines(result_path(root, dataset, config, fold, kind="curves"))
