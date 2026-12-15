"""Run Stage 2 learning curves with the five fitted Stage 1 experts."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness import SCENARIOS
from stage2_baselines import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--scenario", action="append", choices=SCENARIOS,
        help="Select one scenario. Repeat for more. Defaults to all four.",
    )

    parser.add_argument(
        "--replicates", nargs="+", type=int,
        help="Zero-based IDs. Defaults to all.",
    )

    parser.add_argument(
        "--train-sizes", nargs="+", type=int, default=[250, 500, 1000, 2000],
        help="Nested training sizes (default: 250 500 1000 2000).",
    )

    args = parser.parse_args()

    sizes = sorted(set(args.train_sizes))

    for scenario in dict.fromkeys(args.scenario or SCENARIOS):
        data = ROOT / "data" / scenario
        meta = json.loads((data / "scenario.json").read_text())
        count = meta["n_replicates"]
        replicates = range(count) if args.replicates is None else sorted(set(args.replicates))

        for replicate in replicates:
            scores = ROOT / "results" / "stage1" / scenario / f"rep_{replicate:02d}" / "target_scores.csv"

            for size in sizes:
                out = ROOT / "results" / "stage2" / scenario / f"{replicate:02d}" / str(size)

                print(f"{scenario} | replicate {replicate} | n={size}", flush=True)
                run(data, out, scores=scores, train_size=size, replicate=replicate)


if __name__ == "__main__":
    main()
