"""Run the whole analysis and write the tables to <out> (default results/analysis).

Stops with a list of problems if runs are missing or inconsistent.
"""
import argparse
from pathlib import Path

from regabl import analysis as an
from regabl import figures
from regabl import results as res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results", help="folder with raw/ and curves/")
    parser.add_argument("--out", default=None, help="default: <root>/analysis")
    parser.add_argument("--fold", type=int, default=1, help="fold for the learning curves")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    out = Path(args.out or Path(args.root) / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    for warning in an.require_complete(args.root):
        print("WARNING:", warning)
    table = res.load_all(args.root)
    wins = an.winners(args.root)
    comp = an.compare_all(table)
    table.to_csv(out / "results.csv", index=False)
    wins.to_csv(out / "winners.csv", index=False)
    an.summarize(table, wins).to_csv(out / "summary.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    an.paper_comparison(comp).to_csv(out / "paper_comparison.csv", index=False)
    (out / "hypotheses.md").write_text(an.format_hypotheses(an.hypotheses(comp)))
    if not args.no_figures:
        figures.make_all(args.root, out / "figures", fold=args.fold)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
