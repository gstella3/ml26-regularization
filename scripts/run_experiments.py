"""Run the experiments: the protocol of src/regabl/search.py on every (dataset, fold).

    python scripts/run_experiments.py --jobs 8                       # everything
    python scripts/run_experiments.py --datasets cnae-9 --folds 0 1  # a part
    python scripts/run_experiments.py --models xgb                   # XGBoost only
    python scripts/run_experiments.py --fake --datasets cnae-9 --folds 0  # pilot

Each (dataset, fold) is one task, run by one process with one thread: first XGBoost,
then the MLP. Runs already saved are skipped: after an interruption (Ctrl-C included),
run the same command again.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from regabl import search, xgb  # regabl first: it loads XGBoost before PyTorch
from regabl.data import DATASETS, EXPECTED_SHAPES, N_FOLDS, fake_fold, load_fold, load_raw
from regabl.parallel import ignore_interrupt, stop_workers

import torch  # noqa: E402,I001  (after regabl, see src/regabl/__init__.py)


MODELS = ("xgb", "mlp")  # order of the runs inside a task


def run_task(root, dataset, fold, fake, device, models=MODELS):
    """One (dataset, fold); runs in a worker process. XGBoost always runs on the CPU."""
    torch.set_num_threads(1)

    def log(message):
        print(f"[{dataset} fold {fold}] {message}", flush=True)

    start = time.perf_counter()
    load = fake_fold if fake else load_fold
    winners = {}
    if "xgb" in models:
        winners.update(xgb.run_fold(root, dataset, fold, load=load, log=log).winners)
    if "mlp" in models:
        winners.update(search.run_fold(root, dataset, fold, load=load, device=device,
                                       log=log).winners)
    missing = [c for c, params in winners.items() if params is None]
    log(f"finished in {(time.perf_counter() - start) / 60:.1f} min; "
        f"configurations without a winner: {missing or 'none'}")
    return winners


def run_parallel(tasks, jobs, args, root):
    """Run the tasks on `jobs` processes; returns the failed ones."""
    failed = []
    pool = ProcessPoolExecutor(max_workers=jobs, initializer=ignore_interrupt)
    try:
        futures = {pool.submit(run_task, root, d, f, args.fake, args.device, args.models): (d, f)
                   for d, f in tasks}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:  # report and let the other tasks finish
                failed.append(futures[future])
                print(f"[{futures[future][0]} fold {futures[future][1]}] FAILED: "
                      f"{error!r}", flush=True)
    except KeyboardInterrupt:
        stop_workers(pool)
        raise
    pool.shutdown()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)),
                        choices=range(N_FOLDS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS,
                        help="xgb, mlp or both (default); in a task XGBoost runs first")
    parser.add_argument("--jobs", type=int, default=1, help="processes in parallel")
    parser.add_argument("--out", help="results folder (default: results, or results/pilot "
                                      "with --fake)")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"),
                        help="for the MLP: cpu (default; with networks this small the GPU "
                             "does not help, and on the CPU the runs are deterministic)")
    parser.add_argument("--fake", action="store_true",
                        help="pilot: random data with the real sizes (fake_fold)")
    args = parser.parse_args()
    args.models = tuple(m for m in MODELS if m in args.models)  # fixed order, no repeats

    root = args.out or ("results/pilot" if args.fake else "results")
    try:
        search.claim_root(root, "fake" if args.fake else "real")
    except ValueError as error:
        sys.exit(f"error: {error}")
    if not args.fake:
        for dataset in args.datasets:  # download once, before the processes start
            load_raw(dataset)

    # longest tasks first (more examples, more steps per epoch)
    # each (dataset, fold) once, even if repeated in the options: one process per file
    tasks = sorted(((d, f) for d in dict.fromkeys(args.datasets)
                    for f in sorted(set(args.folds))),
                   key=lambda task: -EXPECTED_SHAPES[task[0]][0])
    print(f"{len(tasks)} tasks, models {' + '.join(args.models)}, {args.jobs} processes, "
          f"results in {root}", flush=True)
    failed = []
    try:
        if args.jobs == 1:
            for dataset, fold in tasks:
                run_task(root, dataset, fold, args.fake, args.device, args.models)
        else:
            failed = run_parallel(tasks, args.jobs, args, root)
    except KeyboardInterrupt:
        print("interrupted: run the same command again to resume", file=sys.stderr)
        sys.exit(130)
    if failed:
        sys.exit(f"failed tasks: {failed}; run the same command again to resume")


if __name__ == "__main__":
    main()
