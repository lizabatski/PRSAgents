"""Summarize saved Stage 1 transfer matrices across replicates in each scenario."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import SCENARIOS
from prsdata import POPS

RESULTS = ROOT / "results" / "stage1"
COHORTS = [*POPS, "NAT"]


def summarize_scenario(scenario):
    metadata = ROOT / "data" / scenario / "scenario.json"
    count = json.loads(metadata.read_text())["n_replicates"]
    matrices = []
    for replicate in range(count):
        path = RESULTS / scenario / f"rep_{replicate:02d}" / "transfer_matrix.csv"
        frame = pd.read_csv(path, index_col=0)
        if frame.shape != (len(POPS), len(COHORTS)):
            raise ValueError(f"Unexpected transfer matrix shape in {path}: {frame.shape}")
        values = frame.loc[POPS, COHORTS].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite transfer accuracy in {path}")
        matrices.append(values)

    transfer = np.stack(matrices)  # replicate, source, evaluation cohort
    sources = pd.Index(POPS, name="source")
    mean = pd.DataFrame(transfer.mean(axis=0), index=sources, columns=COHORTS)
    cell_se = transfer.std(axis=0, ddof=1) / np.sqrt(count)
    se = pd.DataFrame(cell_se, index=sources, columns=COHORTS)

    # Average cells within each replicate first. NAT has no matched discovery source.
    square = transfer[:, :, :len(POPS)]
    diagonal = np.eye(len(POPS), dtype=bool)
    metrics = {
        "matched": square[:, diagonal].mean(axis=1),
        "off_diagonal": square[:, ~diagonal].mean(axis=1),
    }
    for col, cohort in enumerate(COHORTS):
        metrics[f"EUR_to_{cohort}"] = transfer[:, POPS.index("EUR"), col]

    replicates = pd.DataFrame(metrics)
    comparisons = pd.DataFrame({
        "mean": replicates.mean(),
        "standard_error": replicates.sem(),
        "replicate_count": count,
    })
    return mean, se, comparisons


def main():
    summaries = {scenario: summarize_scenario(scenario) for scenario in SCENARIOS}
    comparisons = {}
    for scenario, (mean, se, comparison) in summaries.items():
        mean.to_csv(RESULTS / scenario / "transfer_mean.csv")
        se.to_csv(RESULTS / scenario / "transfer_se.csv")
        comparisons[scenario] = comparison
    combined = pd.concat(comparisons, names=["scenario", "comparison"])
    combined.to_csv(RESULTS / "transfer_comparisons.csv")
    print(f"Saved transfer means and standard errors for {len(summaries)} scenarios under {RESULTS}")


if __name__ == "__main__":
    main()
