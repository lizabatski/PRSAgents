"""Check release alignment metadata. Run from the PRSAgents root."""

import json
from pathlib import Path

import numpy as np

data = Path("data")
with np.load(data / "common/eval_genotypes.npz") as ref:
    blocks = ref["block_of_snp"]
positions = json.loads((data / "shared_effects/windows.json").read_text())["snp_positions"]

for scenario in ("shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"):
    folder = data / scenario
    windows = json.loads((folder / "windows.json").read_text())
    with np.load(folder / "sumstats.npz") as stats, np.load(folder / "genotypes.npz") as geno:
        np.testing.assert_equal(geno["dosage"].shape[-1], len(blocks), err_msg=scenario)
        np.testing.assert_array_equal(stats["block_of_snp"], blocks, err_msg=scenario)
    np.testing.assert_array_equal(windows["window_of_snp"], blocks, err_msg=scenario)
    np.testing.assert_array_equal(windows["snp_positions"], positions, err_msg=scenario)

print("PASS: Variant counts, LD block maps, and SNP positions agree.")
