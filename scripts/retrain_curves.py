"""Learning curves of every configuration's winner (the runs saved only B1 and CT).

    python scripts/retrain_curves.py --root results/real --jobs 4

Retrains the 4 selection runs (seeds 100-103) of each winner, for every (dataset, fold)
with complete selection rows, and writes the curves to <out>/curves/ (default
<root>/retrained), plus <out>/retrain_check.csv: for each fold, the largest difference
between the retrained runs and the saved ones (0 on the machine of the runs). Folds
already done are skipped. Refuses to start if the training code differs from the runs'
commit (DATA_KIND). Test data are never loaded. Details: src/regabl/retrain.py.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from regabl import retrain  # regabl first: it loads XGBoost before PyTorch
from regabl.data import DATASETS, N_FOLDS, load_raw

import torch  # noqa: E402,I001  (after regabl, see src/regabl/__init__.py)

FIELDS = ("dataset", "fold", "trainings", "curves", "max_diff_bacc", "max_diff_loss",
          "max_diff_curves")


def run_task(root, out, dataset, fold, device):
    torch.set_num_threads(1)
    return retrain.retrain_fold(root, out, dataset, fold, device=device)


def write_checks(path, checks):
    """Merge the new rows into <out>/retrain_check.csv (one row per dataset and fold)."""
    rows = {}
    if path.exists():
        with open(path) as handle:
            rows = {(r["dataset"], int(r["fold"])): r for r in csv.DictReader(handle)}
    for row in retrain.check_rows(checks):
        rows[(row["dataset"], row["fold"])] = row
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        order = {d: i for i, d in enumerate(DATASETS)}
        for key in sorted(rows, key=lambda k: (order.get(k[0], 99), k[1])):
            writer.writerow(rows[key])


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

    commit = retrain.runs_commit(args.root)
    changed = retrain.changed_training_code(commit) if commit else None
    if changed:
        sys.exit(f"error: training code changed since the runs' commit {commit}: "
                 f"{', '.join(changed)}; the retrained runs would not be the saved ones")
    if changed is None:
        print("WARNING: cannot compare the training code with the runs' commit "
              "(no Git or no real DATA_KIND); the check below still compares the runs")
    for dataset in dict.fromkeys(args.datasets):  # download once, before the processes
        load_raw(dataset)
    tasks = [(d, f) for d in dict.fromkeys(args.datasets) for f in sorted(set(args.folds))]
    print(f"{len(tasks)} folds, {args.jobs} processes, curves in {out}", flush=True)
    checks = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_task, args.root, out, d, f, args.device) for d, f in tasks]
        for future in as_completed(futures):
            check = future.result()
            checks.append(check)
            if check.skipped:
                print(f"{check.dataset} fold {check.fold}: already done", flush=True)
                continue
            print(f"{check.dataset} fold {check.fold}: {check.trainings} trainings, "
                  f"{check.curves} curves; largest difference from the saved runs: "
                  f"bacc {check.max_diff['bacc']:.2g}, loss {check.max_diff['loss']:.2g}, "
                  f"B1/CT curves {check.curve_diff:.2g}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_checks(out / retrain.CHECK_FILE, checks)
    print(f"check written to {out / retrain.CHECK_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
