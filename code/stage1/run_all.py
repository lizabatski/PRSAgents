"""Fit the selected replicates and summarize transfer accuracy for each scenario."""
import argparse

import pandas as pd

from harness import SCENARIOS
from prsdata import n_replicates
from .fit import RESULTS, ROOT, run_replicate


def summarize(matrices):
    rows = pd.concat(matrices, names=["replicate", "source"])
    scores = rows.reset_index().melt(
        id_vars=["replicate", "source"], var_name="cohort", value_name="incremental_r2"
    )
    return scores.groupby(["source", "cohort"], sort=False)["incremental_r2"].agg(
        mean="mean", standard_error="sem", replicate_count="count"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--replicates", nargs="+", type=int, help="Zero-based replicate IDs (default: all)")
    args = parser.parse_args(argv)

    for scenario in dict.fromkeys(args.scenarios):
        count = n_replicates(str(ROOT / "data" / scenario))
        replicates = sorted(set(args.replicates)) if args.replicates else list(range(count))
        if min(replicates) < 0 or max(replicates) >= count:
            parser.error(f"{scenario} has replicate IDs 0 through {count - 1}")

        matrices = {rep: run_replicate(scenario, rep) for rep in replicates}
        name = "transfer_summary"
        if len(replicates) < count:
            name += "_reps_" + "_".join(f"{rep:02d}" for rep in replicates)
        out = RESULTS / scenario / f"{name}.csv"
        summarize(matrices).to_csv(out)
        print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
