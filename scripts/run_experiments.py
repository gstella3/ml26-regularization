import argparse
import json
import os
import subprocess
from pathlib import Path

import torch

from regabl.demo import run_one


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "nessun-commit"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], choices=range(5))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", default="results/raw")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        path = out / f"digits_fold{fold}.json"
        if path.exists():
            print(f"fold {fold}: gia' fatto, salto")
            continue
        result = run_one(fold, args.device, args.epochs)
        result.update(commit=git_commit(), device=args.device, torch=torch.__version__)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        os.replace(tmp, path)
        print(f"fold {fold}: train {result['train_bacc']:.3f}  val {result['val_bacc']:.3f}")


if __name__ == "__main__":
    main()
