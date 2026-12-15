"""Compare Gaussian BLocPRS with the full-size Stage 2 baselines in all scenarios.

Use the project dependencies plus statsmodels and the authors' checkout at
https://github.com/JackSong88/blocprs (45848cb2ac2e88cb36496bc03e6758a311dfae43).
Run from PRSAgents with python code/blocprs/run_blocprs.py --blocprs ../blocprs
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code" / "stage3"))
from folds import fold_path, load_folds
from harness import Dataset, SCENARIOS
from models import incremental_r2

RESULTS = ROOT / "results"
LAMBDAS = np.logspace(-3, 3, 25)  # Upstream Gaussian default grid
BASELINES = ["best_single", "multiprs", "genotype_ridge", "stage2_moe"]


def window_scores(d, weights, fit_ids, ids):
    """Return raw block contributions in participant, window, source order."""
    scaler = StandardScaler().fit(d.dosage[fit_ids])
    x = scaler.transform(d.dosage[ids])
    blocks = [d.block_of_snp == w for w in range(d.n_windows)]
    return np.stack([x[:, mask] @ weights[:, mask].T for mask in blocks], axis=1)


def run_replicate(data, scenario, rep, out):
    from blocprs import BLocPRS, PRSData

    d = Dataset(str(data / scenario), rep)
    train, val, test = d.idx_train, d.idx_val, d.idx_test
    folds = load_folds(fold_path(scenario, rep), train)
    stage1 = RESULTS / "stage1" / scenario / f"rep_{rep:02d}"
    with np.load(stage1 / "source_weights.npz") as sources:
        weights = sources["weights"]
        names = [f"{pop}_viprs" for pop in sources["populations"]]
    windows = [f"block_{w}" for w in range(d.n_windows)]

    def panel(scores, ids, labeled=False):
        return PRSData(scores, names, windows, covariates=d.C[ids],
                       covariate_names=d.cov_names, sample_ids=ids,
                       y=d.y[ids] if labeled else None)

    # External CV lets us reuse the exact saved IDs and refit genotype scaling
    # on each fitting fold. The authors' model handles the PRS transformations.
    scores = np.empty((len(LAMBDAS), 3))
    for fold in (1, 2, 3):
        held = folds == fold
        x = window_scores(d, weights, train[~held], train)
        fit = panel(x[~held], train[~held], labeled=True)
        check = panel(x[held], train[held], labeled=True)
        for i, penalty in enumerate(LAMBDAS):
            model = BLocPRS(family="gaussian", lambda_=penalty).fit(fit)
            scores[i, fold - 1] = model.score(check)
    means = scores.mean(axis=1)
    best = int(means.argmax())
    cv = pd.DataFrame(scores, columns=["fold_1_r2", "fold_2_r2", "fold_3_r2"])
    cv.insert(0, "lambda", LAMBDAS)
    cv.insert(0, "replicate", rep)
    cv["mean_incremental_r2"] = means
    cv["selected"] = cv.index == best

    x = window_scores(d, weights, train, np.arange(len(d.C)))
    exported = pd.read_csv(stage1 / "target_scores.csv").set_index("iid").loc[:, names]
    rebuilt = StandardScaler().fit(x[train].sum(axis=1)).transform(x.sum(axis=1))
    np.testing.assert_allclose(rebuilt, exported.loc[np.arange(len(x))], atol=1e-6)
    model = BLocPRS(family="gaussian", lambda_=LAMBDAS[best]).fit(panel(x[train], train, True))

    def predict(ids):
        # predict_linear returns standardized phenotypes, whereas Stage 2 MSE
        # and the submission CSVs use the original target units.
        z = model.predict_linear(panel(x[ids], ids))
        return model.scaler_.y_mean + model.scaler_.y_sd * z

    pv, pt = predict(val), predict(test)
    if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
        raise ValueError(f"Nonfinite predictions in replicate {rep}")
    metrics = pd.read_csv(RESULTS / "stage2" / scenario / f"{rep:02d}" / "2000"
                          / "validation_metrics.csv").set_index("method")
    if sorted(metrics.index) != sorted(BASELINES) or not metrics.n_train.eq(len(train)).all():
        raise ValueError(f"Unexpected Stage 2 baselines or training size in replicate {rep}")
    metrics.loc["blocprs", "validation_incremental_r2"] = incremental_r2(d.y[val], pv, d.C[val])
    metrics.loc["blocprs", "validation_mse"] = np.mean((d.y[val] - pv)**2)
    metrics.loc["blocprs", "n_train"] = len(train)
    metrics["replicate"] = rep
    rep_out = out / f"rep_{rep:02d}"
    rep_out.mkdir(parents=True, exist_ok=True)
    for split, ids, pred in (("validation", val, pv), ("test", test, pt)):
        pd.DataFrame({"iid": ids, "prediction": pred}).to_csv(
            rep_out / f"{split}_predictions.csv", index=False)
    return metrics.reset_index(), cv


def compare(metrics):
    """Pair by replicate before averaging. Positive gains favor BLocPRS."""
    summary = pd.DataFrame(index=pd.Index(BASELINES + ["blocprs"], name="method"))
    summary["replicates"] = metrics.replicate.nunique()
    for metric, sign in (("incremental_r2", 1), ("mse", -1)):
        values = metrics.pivot(index="replicate", columns="method", values=f"validation_{metric}")
        if values.index.tolist() != list(range(10)) or not np.isfinite(values.to_numpy()).all():
            raise ValueError("Incomplete paired comparisons")
        gains = values.rsub(values["blocprs"], axis=0) * sign
        summary[f"mean_{metric}"] = values.mean()
        summary[f"se_{metric}"] = values.sem()
        summary[f"blocprs_gain_{metric}"] = gains.mean()
        summary[f"paired_se_{metric}"] = gains.sem()
        summary[f"blocprs_wins_{metric}"] = (gains > 0).sum()
    return summary


def run_scenario(data, scenario, out):
    rows, tuning = [], []
    for rep in range(10):
        metrics, cv = run_replicate(data, scenario, rep, out)
        rows.append(metrics)
        tuning.append(cv)
        print(f"{scenario} replicate {rep:02d} complete", flush=True)
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(out / "validation_metrics.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(out / "cv_scores.csv", index=False)
    return compare(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="v3 data directory")
    parser.add_argument("--blocprs", type=Path, default=ROOT.parent / "blocprs",
                        help="Path to JackSong88/blocprs checkout")
    parser.add_argument("--out", type=Path, default=RESULTS / "blocprs")
    args = parser.parse_args()
    if not (args.blocprs / "model" / "blocprs" / "model.py").is_file():
        parser.error("Pass --blocprs pointing to a checkout of https://github.com/JackSong88/blocprs")
    sys.path[:0] = [str(args.blocprs / "model"), str(args.blocprs)]
    summaries = {scenario: run_scenario(args.data, scenario, args.out / scenario)
                 for scenario in SCENARIOS}
    summary = pd.concat(summaries, names=["scenario", "method"])
    summary.to_csv(args.out / "comparison.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
