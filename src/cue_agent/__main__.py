"""CLI for the measured credit-card experiment."""
from argparse import ArgumentParser
from pathlib import Path

from .copilot_eval import experiment


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--export-dpo", type=Path, default=Path("outputs/dpo_trajectories.jsonl"))
    parser.add_argument("--curve-out", type=Path, default=Path("outputs/lambda_pareto.csv"))
    args = parser.parse_args()
    experiment(args.runs, args.export_dpo, args.curve_out)


if __name__ == "__main__":
    main()
