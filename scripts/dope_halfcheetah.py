"""Prepare a D4RL-v2 request and the eleven DOPE HalfCheetah candidates for the rank CLI."""
import argparse
from pathlib import Path

from dope_benchmark import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-jsonl", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    prepare(args.catalog_jsonl, args.dataset, args.out, args.budget, args.seed)
