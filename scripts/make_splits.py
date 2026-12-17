"""Create the split files missing in splits/ (they ship with the code).

Existing split files are never changed, unless --force: the results depend on them.
"""
import argparse
import json

import numpy as np
import sklearn

from regabl import data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing splits (invalidates previous results)")
    args = parser.parse_args()

    todo = [d for d in data.DATASETS
            if args.force or not (data.SPLITS_DIR / f"{d}.csv").exists()]
    if not todo:
        print("split files already present for every dataset: nothing done")
        return

    for dataset in todo:
        _, y, _ = data.load_raw(dataset)
        parts = data.assign_parts(y)
        path = data.save_splits(dataset, y, parts)
        print(f"{path}: part sizes {np.bincount(parts).tolist()}")

    versions = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
    info_path = data.SPLITS_DIR / "info.json"
    if args.force or not info_path.exists():
        info = {"split_seed": data.SPLIT_SEED, **versions}
    else:  # keep the versions of the first files; record those of the files added later
        info = json.loads(info_path.read_text())
        info.setdefault("added", {}).update({dataset: versions for dataset in todo})
    info_path.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
