"""Run the whole analysis and write tables and figures to <out> (default <root>/analysis).

Stops with the list of problems if a run that should exist is missing or inconsistent;
diverged runs and folds without a winner are counted and reported.
--datasets and --folds restrict the analysis, for example to the pilot; the learning
curves are the mean over the analysed folds and need the retrained curves in
<root>/retrained (scripts/retrain_curves.py): without them they are not written.
"""
import argparse
import sys
from pathlib import Path

import regabl  # noqa: F401  (before torch: src/regabl/__init__.py)
from regabl import analysis as an
from regabl import figures, retrain
from regabl.data import DATASETS, N_FOLDS

# name of the CSV file -> table of analysis.analyze()
CSV_TABLES = ("results", "winners", "summary", "comparisons", "hypotheses",
              "paper_comparison", "chosen_values", "grid_boundary", "divergence",
              "times_per_training", "times_total")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results", help="folder with raw/ and curves/")
    parser.add_argument("--out", default=None, help="default: <root>/analysis")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(N_FOLDS),
                        default=list(range(N_FOLDS)))
    parser.add_argument("--compact-configs", nargs="+", default=None,
                        help="rows of the compact table, in order "
                             "(default: figures.COMPACT_ROWS, fixed before the experiments)")
    parser.add_argument("--curves-all", default=None,
                        help=f"retrained curves of every configuration "
                             f"(default: <root>/{retrain.FOLDER})")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out or Path(args.root) / "analysis")
    unknown = [name for name in args.compact_configs or ()
               if name not in an.CONFIGS and name not in figures.PAPER_ROWS]
    if unknown:
        parser.error(f"--compact-configs: unknown rows {unknown}; use configurations "
                     f"{list(an.CONFIGS)} or {list(figures.PAPER_ROWS)}")
    datasets = list(dict.fromkeys(args.datasets))  # each once, in the order given
    folds = sorted(set(args.folds))

    try:
        tables = an.analyze(args.root, datasets, folds)
    except ValueError as error:
        print(f"analysis stopped: {error}", file=sys.stderr)
        return 1
    for warning in tables["warnings"]:
        print("WARNING:", warning)
    out.mkdir(parents=True, exist_ok=True)
    for name in CSV_TABLES:
        tables[name].drop(columns="params", errors="ignore").to_csv(out / f"{name}.csv",
                                                                    index=False)
    (out / "hypotheses.md").write_text(an.format_hypotheses(tables["hypotheses"]),
                                      encoding="utf-8")
    if not args.no_figures:
        curves_all = Path(args.curves_all or Path(args.root) / retrain.FOLDER)
        figures.make_all(out / "figures", tables, compact_configs=args.compact_configs,
                         curves_all=curves_all)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
