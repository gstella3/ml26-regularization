"""Create the split files in splits/ (run once, then commit them)."""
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

    existing = [d for d in data.DATASETS if (data.SPLITS_DIR / f"{d}.csv").exists()]
    if existing and not args.force:
        print(f"split files already present for {existing}: nothing done")
        return

    for dataset in data.DATASETS:
        _, y, _ = data.load_raw(dataset)
        parts = data.assign_parts(y)
        path = data.save_splits(dataset, y, parts)
        print(f"{path}: part sizes {np.bincount(parts).tolist()}")

    info = {"split_seed": data.SPLIT_SEED, "scikit-learn": sklearn.__version__,
            "numpy": np.__version__}
    (data.SPLITS_DIR / "info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
