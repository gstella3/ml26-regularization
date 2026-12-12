"""Protocol of one fold: search, rerun, selection and final runs (docs/search.md).

For one (dataset, fold), every configuration of experiments.py:
1. search: each combination of its grid, trained on the training set with seed 100;
2. rerun: its RERUN_TOP best combinations, trained again with seeds 101-103;
3. selection: the combination with the best mean over the 4 seeds;
4. final: the winner trained on training + validation with seeds 0-4, tested once.
The test set is loaded only after every choice of the fold is made. Runs already
saved are skipped, so an interrupted fold resumes where it stopped.
"""
import filecmp
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from regabl import experiments as exp
from regabl import results as res
from regabl import train as tr
from regabl.data import load_fold

CURVE_CONFIGS = ("B1", "CT")  # per-epoch curves are saved only for these (poster)
(SEARCH_SEED,) = exp.PHASE_SEEDS["search"]
ROOT_MARKER = "DATA_KIND"
BACC_DIGITS = 10  # equal balanced accuracies may differ in the last float digits


def frozen(params):
    return tuple(sorted(params.items()))


def training_regs(config):
    """Regularizers that change the training of `config` (SE and SWA do not)."""
    return exp.CONFIGS[config][0] - exp.PREDICTOR_ONLY


def family_predictors(regs):
    """Predictors of every configuration trained with `regs`: one run serves them all."""
    names = {tr.predictor_of(active) for active, _ in exp.CONFIGS.values()
             if active - exp.PREDICTOR_ONLY == regs}
    return tuple(sorted(names, key=tr.PREDICTORS.index))


def search_plan(configs, dataset=None):
    """Search trainings for `configs`, each once: [(regs, params, configurations served)].

    The grids are those of `dataset` (experiments.grid).

    Configurations in SEARCH_FROM have no search of their own: they use the runs of
    their parent, which is therefore searched even if it is not in `configs`.
    """
    owners = {exp.SEARCH_FROM.get(c, c) for c in configs}
    plan = {}
    for config in exp.CONFIGS:  # fixed order
        if config in owners:
            regs = training_regs(config)
            for params in exp.grid(config, dataset):
                plan.setdefault((regs, frozen(params)), (params, []))[1].append(config)
    return [(regs, params, served) for (regs, _), (params, served) in plan.items()]


def is_valid(row):
    """A run is valid if its validation metrics are finite (a diverged run is not)."""
    val = row["val"]
    return val is not None and val["bacc"] is not None and val["loss"] is not None


def _dataset_of(rows):
    """The dataset of `rows`, which all belong to one (None if they do not say)."""
    found = {r.get("dataset") for r in rows}
    if len(found) > 1:
        raise ValueError(f"rows of more than one dataset: {sorted(map(str, found))}")
    return next(iter(found), None)


def _grid_position(config, dataset):
    """Rank in the grid of `config` on `dataset`, used to break exact ties."""
    position = {frozen(p): i for i, p in enumerate(exp.grid(config, dataset))}

    def rank(params):
        if frozen(params) not in position:
            raise ValueError(f"{config}: saved run with {params}, not in the current grid: "
                             "the design changed after these runs, use a new results folder")
        return position[frozen(params)]
    return rank


def order_key(bacc, loss, rank):
    """Sort key: higher balanced accuracy, then lower loss, then grid order.

    The balanced accuracy is rounded: the same fraction of correct examples per class
    can give floats that differ in the last digit, which would skip the tie-break.
    """
    return (-round(bacc, BACC_DIGITS), loss, rank)


def top_combinations(rows, config, k=None):
    """The k best search combinations of `config` (default RERUN_TOP).

    Order: validation balanced accuracy, then lower validation loss, then the order of
    the grid. Diverged runs are never taken, so fewer than k may be returned.
    """
    k = exp.RERUN_TOP if k is None else k
    rank = _grid_position(config, _dataset_of(rows))
    search = [r for r in rows if r["phase"] == "search" and is_valid(r)]
    search.sort(key=lambda r: order_key(r["val"]["bacc"], r["val"]["loss"], rank(r["params"])))
    return [r["params"] for r in search[:k]]


def select_winner(rows, config):
    """Winner of `config`: among the top combinations, the best mean over seeds 100-103.

    Ties: lower mean validation loss, then grid order. A combination with a diverged
    run among its 4 seeds is never chosen. Returns None if no combination is valid, or
    if each of the top combinations has a diverged run (docs/search.md);
    raises ValueError if a rerun is missing.
    """
    rank = _grid_position(config, _dataset_of(rows))
    seeds = exp.PHASE_SEEDS["search"] + exp.PHASE_SEEDS["rerun"]
    by_run = {(r["seed"], frozen(r["params"])): r for r in rows
              if r["phase"] in ("search", "rerun")}
    best = None
    for params in top_combinations(rows, config):
        runs = [by_run.get((seed, frozen(params))) for seed in seeds]
        if any(run is None for run in runs):
            raise ValueError(f"{config}: runs missing for {params}")
        if not all(is_valid(run) for run in runs):
            continue
        bacc = sum(run["val"]["bacc"] for run in runs) / len(runs)
        loss = sum(run["val"]["loss"] for run in runs) / len(runs)
        key = order_key(bacc, loss, rank(params))
        if best is None or key < best[0]:
            best = (key, params)
    return None if best is None else best[1]


def check_saved_rows(root, dataset, fold):
    """Raise ValueError if a saved run is not in the current design of its configuration.

    After a change of the design (a parameter or a value added or removed) the runs
    already saved belong to another experiment: they go in a new results folder.
    """
    for config in exp.CONFIGS:
        path = res.result_path(root, dataset, config, fold)
        for row in res.read_records(path):
            if not exp.fits(config, row["params"], dataset):
                raise ValueError(f"{path}: run with {row['params']}, not in the current grid "
                                 f"of {config}: the design changed after these runs, use a "
                                 "new results folder")


@dataclass
class FoldSummary:
    winners: dict = field(default_factory=dict)  # config -> params, or None
    trained: int = 0                            # trainings done in this call
    saved: int = 0                              # rows written in this call
    diverged: int = 0                           # rows of diverged runs written


def run_fold(root, dataset, fold, *, configs=None, load=load_fold, train=tr.train_run,
             device="cpu", commit=None, log=print):
    """Run (or resume) the whole protocol for one fold; returns a FoldSummary.

    `load(dataset, fold, final, numeric)` gives the data (load_fold, or fake_fold for
    the pilot); `train` is train.train_run (replaced only in tests).
    """
    configs = list(exp.CONFIGS) if configs is None else [c for c in exp.CONFIGS if c in configs]
    commit = res.get_commit() if commit is None else commit
    check_saved_rows(root, dataset, fold)
    done = {c: res.done_keys(root, dataset, c, fold) for c in exp.CONFIGS}
    summary, cache, uncounted = FoldSummary(), {}, set()
    start = time.perf_counter()

    def needed(config, phase, seed, params):
        return res.run_key(phase, seed, params) not in done[config]

    loaded = {}

    def data_for(params, final):
        # one preprocessing per numeric transformation, loaded when first needed
        key = (params["numeric"], final)
        if key not in loaded:
            loaded[key] = load(dataset, fold, final=final, numeric=params["numeric"])
        return loaded[key]

    def fit(regs, params, seed, final):
        # identical trainings (same regularizers, parameters, seed, data) run once
        key = (regs, frozen(params), seed, final)
        if key not in cache:
            cache[key] = train(data_for(params, final), regs, params, seed,
                               predictors=family_predictors(regs), curves=not final,
                               device=device)
            summary.trained += 1
            uncounted.add(key)
        return cache[key], key

    def save(config, phase, seed, params, trained):
        run, key = trained
        # the duration of a training goes on the first of its rows only: summing
        # `seconds` gives the computing time
        seconds = run.seconds if key in uncounted else 0.0
        uncounted.discard(key)
        metrics = run.metrics[tr.predictor_of(exp.CONFIGS[config][0])]
        evaluation = {"test": metrics["eval"]} if phase == "final" else {"val": metrics["eval"]}
        record = res.make_record(dataset, config, fold, phase, seed, params, metrics["train"],
                                 **evaluation, seconds=seconds, device=device, commit=commit)
        # the curve before the row: the row marks the run as done
        if phase != "final" and config in CURVE_CONFIGS:
            res.append_curve(root, record, run.history)
        res.append_record(root, record)
        done[config].add(res.run_key(phase, seed, params))
        summary.saved += 1
        summary.diverged += run.diverged

    def progress(phase):
        log(f"{phase} done: {summary.trained} trainings, {summary.saved} rows, "
            f"{summary.diverged} diverged, {time.perf_counter() - start:.0f} s")

    # 1. search (seed 100), one training for all the configurations that share it
    for regs, params, served in search_plan(configs, dataset):
        todo = [c for c in served if needed(c, "search", SEARCH_SEED, params)]
        if todo:
            trained = fit(regs, params, SEARCH_SEED, final=False)
            for config in todo:
                save(config, "search", SEARCH_SEED, params, trained)
    cache.clear()
    progress("search")

    # 2. rerun of the best combinations (seeds 101-103)
    for config in configs:
        rows = res.load_selection_rows(root, dataset, config, fold)
        for params in top_combinations(rows, config):
            for seed in exp.PHASE_SEEDS["rerun"]:
                if needed(config, "rerun", seed, params):
                    trained = fit(training_regs(config), params, seed, final=False)
                    save(config, "rerun", seed, params, trained)
    progress("rerun")

    # 3. selection: every choice of the fold is made before the test set is loaded
    for config in configs:
        rows = res.load_selection_rows(root, dataset, config, fold)
        summary.winners[config] = select_winner(rows, config)
        if summary.winners[config] is None:
            reason = ("every search run diverged" if not top_combinations(rows, config) else
                      "each of the best combinations has a diverged rerun")
            log(f"{config}: no winner ({reason}), no final runs")
    cache.clear()
    loaded.clear()

    # 4. final runs: training + validation, seeds 0-4, evaluated on the test set
    for config, params in summary.winners.items():
        if params is None:
            continue
        for seed in exp.PHASE_SEEDS["final"]:
            if needed(config, "final", seed, params):
                trained = fit(training_regs(config), params, seed, final=True)
                save(config, "final", seed, params, trained)
    progress("final")
    return summary


def check_commit(commit, fake, no_git=False):
    """Real experiments run only from committed code (docs/search.md).

    `no_git` is for a copy of the code without Git (the zip of the submission): the
    version cannot be checked and the rows get the commit 'unknown'.
    """
    if no_git and commit != "unknown":
        raise ValueError(f"--no-git is only for a copy without Git; this one is at {commit}")
    if fake:
        return
    if commit.endswith("-dirty"):
        raise ValueError(f"code version {commit!r}: commit the changes and remove (or add to "
                         "Git) the untracked files before running the experiments; only the "
                         "pilot, --fake, may run on uncommitted code")
    if commit == "unknown" and not no_git:
        raise ValueError("code version unknown: no Git here; in a copy of the code without "
                         "Git (the zip of the submission) add --no-git")


def claim_root(root, kind, commit=None):
    """Mark `root` as holding "real" or "fake" results; refuse to mix the two.

    A folder of real results also keeps the commit of its first run and refuses any
    other: resuming with another version of the code would mix two experiments.
    """
    if kind not in ("real", "fake"):
        raise ValueError(f"kind must be 'real' or 'fake', got {kind!r}")
    if kind == "real" and not commit:
        raise ValueError("real results need the commit of the code")
    expected = f"real {commit}" if kind == "real" else "fake"
    marker = Path(root) / ROOT_MARKER
    if marker.exists():
        found = marker.read_text().strip()
        if found == expected:
            return
        found_kind, _, found_commit = found.partition(" ")
        if found_kind != kind:
            raise ValueError(f"{root} holds {found_kind} results: use another folder for "
                             f"{kind} ones")
        raise ValueError(f"{root} holds results of commit {found_commit or '?'}, not {commit}: "
                         f"resume with that commit (git checkout {found_commit}) or use "
                         "another folder")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(expected + "\n")


def _files(folder):
    return sorted(p.relative_to(folder) for p in Path(folder).rglob("*") if p.is_file())


def copy_runs(source, dest, datasets):
    """Copy the rows and curves of `datasets` from the real results in `source` to `dest`.

    For a folder in which only the other datasets are run again (docs/decisions.md,
    08/12): the copied rows keep the commit of the code that wrote them. A dataset
    already in `dest` is left as it is if its files are the same, otherwise refused.
    """
    _check_source(source, datasets)
    for dataset in datasets:
        for kind in ("raw", "curves"):
            src = Path(source) / kind / dataset
            if src.exists():
                copy_folder(src, Path(dest) / kind / dataset)


def copy_folder(src, dst):
    """Copy folder `src` to `dst`; if `dst` exists, check that it has the same files."""
    if Path(dst).exists():
        same = _files(src) == _files(dst) and all(
            filecmp.cmp(Path(src) / name, Path(dst) / name, shallow=False)
            for name in _files(src))
        if not same:
            raise ValueError(f"{dst} differs from {src}: not overwritten")
        return
    shutil.copytree(src, dst)


def _check_source(source, datasets):
    marker = Path(source) / ROOT_MARKER
    if not marker.exists() or marker.read_text().split()[:1] != ["real"]:
        raise ValueError(f"{source} does not hold real results")
    for dataset in datasets:
        if not (Path(source) / "raw" / dataset).exists():
            raise ValueError(f"{source} has no runs of {dataset}")


def _in_current_grid(row, dataset):
    """True for an MLP search or rerun row whose parameters are in the current grid."""
    params = {**exp.PARAM_DEFAULTS, **row["params"]}
    return row["phase"] in ("search", "rerun") and exp.fits(row["config"], params, dataset)


def copy_selection_runs(source, dest, datasets):
    """Copy to `dest` the MLP search and rerun rows of `datasets` in `source` that are in
    the current grid of their configuration, with their curves, and every XGBoost row.

    For a grid made smaller after the runs (docs/decisions.md, 12/12): the rows kept are
    the runs the smaller grid makes, and keep the commit of the code that wrote them. The
    final runs are not copied, because the winner can change: run_fold makes them again
    (training is deterministic, so an unchanged winner gets the same rows). The copied
    lines go first, unchanged; a file of `dest` that does not start with them is refused,
    so copying again after a run (which only appends lines) does nothing.
    """
    _check_source(source, datasets)
    for dataset in datasets:
        for kind in ("raw", "curves"):
            folder = Path(source) / kind / dataset
            if not folder.exists():
                continue
            for name in _files(folder):
                lines = (folder / name).read_text(encoding="utf-8").splitlines(keepends=True)
                if name.parts[0] != "XGB":
                    lines = [line for line in lines
                             if _in_current_grid(json.loads(line), dataset)]
                text, target = "".join(lines), Path(dest) / kind / dataset / name
                if target.exists():
                    if not target.read_text(encoding="utf-8").startswith(text):
                        raise ValueError(f"{target} does not start with the rows of "
                                         f"{folder / name} in the current grid: not overwritten")
                elif text:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
