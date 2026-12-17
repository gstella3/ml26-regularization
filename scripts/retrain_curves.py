"""Learning curves of every configuration's winner (the runs saved only B1 and CT).

    python scripts/retrain_curves.py --root results/real --jobs 4

Retrains the 4 selection runs (seeds 100-103) of each winner, for every (dataset, fold)
with complete selection rows, and writes the curves to <out>/curves/ (default
<root>/retrained), plus <out>/retrain_check.csv: for each fold, the largest difference
between the retrained runs and the saved ones (0 on the machine of the runs), written
after every fold. Folds already done are skipped: after an interruption (Ctrl-C
included), run the same command again. Test data are never loaded. Details:
src/regabl/retrain.py.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from regabl import retrain  # regabl first: it loads XGBoost before PyTorch
from regabl.data import DATASETS, N_FOLDS, load_raw
from regabl.parallel import ignore_interrupt, stop_workers

import torch  # noqa: E402,I001  (after regabl, see src/regabl/__init__.py)


def run_task(root, out, dataset, fold, device):
    torch.set_num_threads(1)
    return retrain.retrain_fold(root, out, dataset, fold, device=device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="results", help="folder with raw/ and curves/")
    parser.add_argument("--out", default=None, help=f"default: <root>/{retrain.FOLDER}")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(N_FOLDS),
                        default=list(range(N_FOLDS)))
    parser.add_argument("--jobs", type=int, default=1, help="processes in parallel")
    parser.add_argument("--device", default="cpu", choices=("cpu",),
                        help="cpu only: the runs were made on the CPU")
    args = parser.parse_args(argv)
    out = Path(args.out or Path(args.root) / retrain.FOLDER)

    for dataset in dict.fromkeys(args.datasets):  # download once, before the processes
        load_raw(dataset)
    tasks = [(d, f) for d in dict.fromkeys(args.datasets) for f in sorted(set(args.folds))]
    print(f"{len(tasks)} folds, {args.jobs} processes, curves in {out}", flush=True)
    check_path = out / retrain.CHECK_FILE
    failed = []
    pool = ProcessPoolExecutor(max_workers=args.jobs, initializer=ignore_interrupt)
    try:
        futures = {pool.submit(run_task, args.root, out, d, f, args.device): (d, f)
                   for d, f in tasks}
        for future in as_completed(futures):
            dataset, fold = futures[future]
            try:
                check = future.result()
            except Exception as error:  # report and let the other folds finish
                failed.append((dataset, fold))
                print(f"{dataset} fold {fold}: FAILED: {error!r}", flush=True)
                continue
            if check.no_winner:
                print(f"{dataset} fold {fold}: no runs with a winner in {args.root}: nothing "
                      "to retrain", flush=True)
                continue
            if check.skipped:
                print(f"{dataset} fold {fold}: already done", flush=True)
                continue
            retrain.write_checks(check_path, retrain.check_rows([check]))
            print(f"{dataset} fold {fold}: {check.trainings} trainings, {check.curves} "
                  f"curves; largest difference from the saved runs: bacc "
                  f"{check.max_diff['bacc']:.2g}, loss {check.max_diff['loss']:.2g}, "
                  f"B1/CT curves {check.curve_diff:.2g}", flush=True)
    except KeyboardInterrupt:
        stop_workers(pool)
        print("interrupted: run the same command again to resume", file=sys.stderr)
        return 130
    pool.shutdown()
    print(f"check in {check_path}")
    if failed:
        print(f"failed folds: {failed}; run the same command again to resume",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
