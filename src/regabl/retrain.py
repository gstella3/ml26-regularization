"""Learning curves of every configuration, by retraining the winners' selection runs.

The runs save the per-epoch curves of B1 and CT only (search.CURVE_CONFIGS). Training on
the CPU is deterministic on one machine: retraining the winner of a configuration with
the seeds of its selection runs (100-103) and the arguments of search.run_fold gives the
same runs, so the curves of the other configurations can be obtained afterwards.

Every retrained run is compared with its saved row (training and validation metrics)
and, for B1 and CT, with the saved curves: on the machine of the runs the differences
are 0; on another machine they are reported, not hidden. Test data are never loaded.
"""
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from regabl import experiments as exp
from regabl import results as res
from regabl import search
from regabl import train as tr
from regabl.data import load_fold

SEEDS = (*exp.PHASE_SEEDS["search"], *exp.PHASE_SEEDS["rerun"])
FOLDER = "retrained"  # default place of the retrained curves: <root>/retrained/curves/...
CHECK_FILE = "retrain_check.csv"  # one row per (dataset, fold), in <out>
# modules whose changes since the runs' commit can change a retrained run
TRAINING_CODE = ("__init__.py", "data.py", "experiments.py", "model.py", "results.py",
                 "search.py", "train.py")


@dataclass
class FoldCheck:
    dataset: str
    fold: int
    skipped: bool = False                         # every curve of the fold already there
    trainings: int = 0
    curves: int = 0                               # curve rows written
    max_diff: dict = field(default_factory=dict)  # "bacc" / "loss" -> largest |difference|
    curve_diff: float = 0.0                       # largest |difference| from saved curves


def _gap(new, old):
    """|new - old|; 0 if both are missing or not finite, inf if only one is."""
    a = None if new is None or not math.isfinite(float(new)) else float(new)
    b = None if old is None or not math.isfinite(float(old)) else float(old)
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    return abs(a - b)


def winners(root, dataset, fold):
    """config -> (winner params, its selection rows), for the configurations with a winner."""
    found = {}
    for config in exp.CONFIGS:
        rows = res.load_selection_rows(root, dataset, config, fold)
        params = search.select_winner(rows, config)
        if params is not None:
            found[config] = (params, rows)
    return found


def retrain_fold(root, out, dataset, fold, *, load=load_fold, train=tr.train_run,
                 device="cpu"):
    """Write <out>/curves/<dataset>/<config>/fold<fold>.jsonl for every configuration with
    a winner: one row per selection seed of the winner, as search.run_fold would have
    saved it (same commit as the run). A fold whose files all exist is skipped; the files
    are written only once every run of the fold is retrained."""
    chosen = winners(root, dataset, fold)
    paths = {c: res.result_path(out, dataset, c, fold, kind="curves") for c in chosen}
    check = FoldCheck(dataset, fold, max_diff={"bacc": 0.0, "loss": 0.0})
    if chosen and all(path.exists() for path in paths.values()):
        check.skipped = True
        return check
    data = {}  # numeric transformation -> data of the fold, loaded when first needed
    cache, written = {}, []
    for config, (params, rows) in chosen.items():
        saved = {(r["seed"], search.frozen(r["params"])): r for r in rows}
        regs = search.training_regs(config)
        for seed in SEEDS:
            key = (regs, search.frozen(params), seed)
            if key not in cache:  # configurations that share a training share the run
                if params["numeric"] not in data:
                    data[params["numeric"]] = load(dataset, fold, final=False,
                                                   numeric=params["numeric"])
                cache[key] = train(data[params["numeric"]], regs, params, seed,
                                   predictors=search.family_predictors(regs), curves=True,
                                   device=device)
            run = cache[key]
            row = saved[(seed, search.frozen(params))]
            metrics = run.metrics[tr.predictor_of(exp.CONFIGS[config][0])]
            for split, got in (("train", metrics["train"]), ("val", metrics["eval"])):
                for name in ("bacc", "loss"):
                    check.max_diff[name] = max(check.max_diff[name],
                                               _gap(got[name], row[split][name]))
            record = res.make_record(dataset, config, fold, row["phase"], seed, params,
                                     metrics["train"], val=metrics["eval"],
                                     seconds=run.seconds, device=device, commit=row["commit"])
            written.append((record, run.history))
    check.trainings = len(cache)
    for path in paths.values():  # a fold interrupted before this point left no file
        path.unlink(missing_ok=True)
    for record, history in written:
        res.append_curve(out, record, history)
    check.curves = len(written)
    # the curves the runs saved (B1 and CT) against the retrained ones
    for config in search.CURVE_CONFIGS:
        if config not in chosen:
            continue
        old = {(r["seed"], search.frozen(r["params"])): r
               for r in res.read_curves(root, dataset, config, fold)}
        for new in res.read_curves(out, dataset, config, fold):
            ref = old.get((new["seed"], search.frozen(new["params"])))
            if ref is None:
                check.curve_diff = math.inf
                continue
            for name in res.CURVE_KEYS:
                gaps = [_gap(a, b) for a, b in zip(new[name], ref[name])]
                if len(new[name]) != len(ref[name]):
                    gaps.append(math.inf)
                check.curve_diff = max(check.curve_diff, *gaps)
    return check


def changed_training_code(commit, repo=None):
    """Files of TRAINING_CODE that differ from `commit` in the Git working copy (an
    empty list if they are the same); None if Git or the commit is not available."""
    repo = Path(repo) if repo else Path(__file__).resolve().parents[2]
    paths = [f"src/regabl/{name}" for name in TRAINING_CODE]
    try:
        found = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", commit, "--",
                                *paths], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return found.stdout.split()


def runs_commit(root):
    """Commit of the runs in <root>, from DATA_KIND ("real <commit>"); None otherwise."""
    marker = Path(root) / "DATA_KIND"
    if not marker.exists():
        return None
    words = marker.read_text().split()
    return words[1] if len(words) == 2 and words[0] == "real" else None


def check_rows(checks):
    """The FoldChecks as rows of retrain_check.csv (skipped folds left out)."""
    return [{"dataset": c.dataset, "fold": c.fold, "trainings": c.trainings,
             "curves": c.curves, "max_diff_bacc": c.max_diff["bacc"],
             "max_diff_loss": c.max_diff["loss"], "max_diff_curves": c.curve_diff}
            for c in checks if not c.skipped]
