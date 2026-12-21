"""Run Stage 2 learning curves with the five fitted Stage 1 experts."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness import SCENARIOS
from stage2_baselines import run


def backfill_validation(data, out, scores, size, replicate):
    """Publish missing validation predictions from a verified replay."""
    archived = pd.read_csv(out / "validation_metrics.csv").set_index("method", verify_integrity=True)
    validation_files = [f"{method}_validation_predictions.csv" for method in archived.index]
    if all((out / name).is_file() for name in validation_files):
        print("Validation predictions already exported", flush=True)
        return

    with TemporaryDirectory(dir=out, prefix=".validation-replay-") as temp:
        replay = Path(temp)
        metrics = run(data, replay, scores=scores, train_size=size, replicate=replicate,
                      replay_archived=True)
        pd.testing.assert_frame_equal(metrics.set_index("method"), archived, rtol=0, atol=1e-8)
        for method in archived.index:
            filename = f"{method}_predictions.csv"
            expected = pd.read_csv(out / filename).set_index("iid", verify_integrity=True)
            actual = pd.read_csv(replay / filename).set_index("iid", verify_integrity=True)
            pd.testing.assert_frame_equal(actual.sort_index(), expected.sort_index(), rtol=0, atol=1e-8)

        for filename in validation_files:
            destination = out / filename
            try:
                os.link(replay / filename, destination)
            except FileExistsError:
                pd.testing.assert_frame_equal(pd.read_csv(destination), pd.read_csv(replay / filename),
                                              rtol=0, atol=1e-8)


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
    parser.add_argument(
        "--backfill-validation", action="store_true",
        help="Replay archived runs and export missing validation CSVs after verifying the results.",
    )
    parser.add_argument("--out", type=Path, help="Results directory for the sweep or archived replay.")

    args = parser.parse_args()

    sizes = sorted(set(args.train_sizes))
    out_root = args.out
    if out_root is None:
        out_root = ROOT / ("results/stage2" if args.backfill_validation else "outputs/stage2_corrected")

    for scenario in dict.fromkeys(args.scenario or SCENARIOS):
        data = ROOT / "data" / scenario
        meta = json.loads((data / "scenario.json").read_text())
        count = meta["n_replicates"]
        replicates = range(count) if args.replicates is None else sorted(set(args.replicates))

        for replicate in replicates:
            scores = ROOT / "results" / "stage1" / scenario / f"rep_{replicate:02d}" / "target_scores.csv"

            for size in sizes:
                out = out_root / scenario / f"{replicate:02d}" / str(size)

                print(f"{scenario} | replicate {replicate} | n={size}", flush=True)
                if args.backfill_validation:
                    backfill_validation(data, out, scores, size, replicate)
                else:
                    run(data, out, scores=scores, train_size=size, replicate=replicate)


if __name__ == "__main__":
    main()
