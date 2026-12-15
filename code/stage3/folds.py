"""Verify the shared Stage 3 training folds or recreate missing CSVs from v3."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
FOLD_DIR = ROOT / "results" / "stage3" / "folds"
FOLD_SEED = 0


def fold_path(scenario, replicate):
    return FOLD_DIR / scenario / f"rep_{replicate:02d}.csv"


def load_folds(path, train_ids):
    """Align saved held-out fold numbers to the caller's training row order."""
    frame = pd.read_csv(path)
    if list(frame.columns) != ["iid", "fold"] or frame.iid.duplicated().any():
        raise ValueError(f"{path} must contain one iid,fold row per training individual")
    if not np.array_equal(np.sort(frame.iid), np.sort(train_ids)):
        raise ValueError(f"{path} does not match the dataset's training IDs")
    counts = frame.fold.value_counts().reindex([1, 2, 3], fill_value=0)
    if counts.tolist() != [667, 667, 666] or len(frame) != 2000:
        raise ValueError(f"{path} must contain 667, 667 and 666 individuals in folds 1, 2 and 3")
    return frame.set_index("iid").loc[train_ids, "fold"].to_numpy(dtype=int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--write-missing", action="store_true", help="Create absent CSVs only")
    args = parser.parse_args()
    catalog = pd.read_csv(ROOT / "dataset_catalog.csv")
    for scenario, rows in catalog.groupby("scenario"):
        with np.load(args.data / scenario / "labels.npz") as labels:
            splits = labels["split"]
        for rep in rows.replicate:
            ids = np.flatnonzero(splits[rep] == 0)
            expected = np.empty(len(ids), dtype=int)
            splitter = KFold(3, shuffle=True, random_state=FOLD_SEED)
            for fold, (_, held_out) in enumerate(splitter.split(ids), start=1):
                expected[held_out] = fold
            path = fold_path(scenario, rep)
            if args.write_missing and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"iid": ids, "fold": expected}).to_csv(path, index=False, mode="x")
            if not np.array_equal(load_folds(path, ids), expected):
                raise ValueError(f"{path} differs from the original seed-{FOLD_SEED} assignment")
    print(f"Verified {len(catalog)} training fold files in {FOLD_DIR}")


if __name__ == "__main__":
    main()
