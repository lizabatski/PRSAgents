"""Plot validation diagnostics for Stage 2 MoEPRS and the confirmed Stage 3 models.

Run with python code/plots/plot_validation_diagnostics.py from the repository root.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize

from plot_results import ROOT, REPS, SCENARIOS, STYLE, mpl, plt, save

sys.path.insert(0, str(ROOT / "code" / "stage3"))
from cv_tools import FrozenMoE, project_scores
from harness import Dataset
from models import incremental_r2


STAGE3 = ROOT / "results" / "stage3"
CONTROLLERS = {"Qwen": ("qwen_outputs", "qwen"), "Random search": ("fixed_search_output", "random")}
METHODS = {"Stage 2 MoEPRS": "#858589", "Qwen": "#008574", "Random search": "#6A51A3"}
BASELINE = next(iter(METHODS))
TERCILES = ("Low", "Middle", "High")
REFERENCES = ("EUR", "AFR", "EAS", "SAS", "NAT")


def european_fraction(dosage, profiles):
    """Fit a nonnegative, unit-sum mixture of reference mean dosages."""
    center = profiles.mean(axis=0)
    profiles = profiles - center
    n_variants = profiles.shape[1]
    gram = profiles @ profiles.T / n_variants
    projections = (dosage - center) @ profiles.T / n_variants
    n_ref = len(profiles)
    initial = np.full(n_ref, 1 / n_ref)
    unit_sum = LinearConstraint(np.ones(n_ref), 1, 1)
    fractions = np.empty(len(dosage))

    for i, projection in enumerate(projections):
        def objective(weights):
            fitted = gram @ weights
            loss = weights @ (fitted / 2 - projection)
            return loss, fitted - projection

        fit = minimize(objective, initial, jac=True, method="SLSQP",
                       bounds=[(0, 1)] * n_ref, constraints=unit_sum, options={"ftol": 1e-12})
        if not fit.success:
            raise RuntimeError(f"Ancestry fit failed for row {i}: {fit.message}")
        fractions[i] = fit.x[REFERENCES.index("EUR")]
    return fractions


def validation_rows(scenario, replicate, profiles):
    d = Dataset(str(ROOT / "data" / scenario), replicate)
    _, _, C, y, train = d.part("train")
    _, _, Cv, yv, val = d.part("val")
    fractions = european_fraction(d.dosage[val], profiles)
    # Rank within the replicate. Individuals tied at a cutoff are ordered by IID.
    order = np.lexsort((val, fractions.round(10)))
    groups = np.array_split(order, len(TERCILES))

    relative_run = f"{scenario}/rep_{replicate:02d}"
    path = ROOT / "results" / "stage1" / relative_run / "source_weights.npz"
    experts = [name for name in d.panel if name.endswith("_viprs")]
    with np.load(path) as archive:
        columns = [f"{population}_viprs" for population in archive["populations"]]
        weights = archive["weights"][[columns.index(name) for name in experts]]
    scores = project_scores(d.dosage, weights, train)
    predictions = {}
    rows = {}

    for method, (folder, subdir) in CONTROLLERS.items():
        run_path = STAGE3 / folder / relative_run / subdir / "cv_results.json"
        run = json.loads(run_path.read_text())
        baseline = run["experiments"][0]["name"]
        configs = {e["name"]: e["config"] for e in run["experiments"] if e["ok"]}
        for label, name in ((BASELINE, baseline), (method, run["selected"])):
            if name not in predictions:
                model = FrozenMoE(configs[name]).fit(scores[train], C, y)
                predictions[name] = model.predict(scores[val], Cv)
            pred = predictions[name]
            metrics = {
                "validation_mse": np.mean((yv - pred)**2),
                "validation_incremental_r2": incremental_r2(yv, pred, Cv),
                "calibration_slope": np.polyfit(pred, yv, 1)[0],
            }
            saved = run["confirmation"][name]
            np.testing.assert_allclose(list(metrics.values()), [saved[key] for key in metrics],
                                       rtol=0, atol=1e-7, err_msg=str(run_path))
            rows[label] = {
                "scenario": scenario, "replicate": replicate, "method": label, **metrics,
                **{f"r2_{tercile.lower()}": incremental_r2(yv[idx], pred[idx], Cv[idx])
                   for tercile, idx in zip(TERCILES, groups)},
            }
    return list(rows.values())


def plot_terciles(values):
    fig, axes = plt.subplots(2, 4, figsize=(8.3, 3.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=.088, right=.989, bottom=.205, top=.84, wspace=.17, hspace=.24)
    fig.suptitle("Validation R² by ancestry tercile", y=.98)
    x = np.arange(len(TERCILES))
    for (scenario, title), (top, bottom) in zip(SCENARIOS.items(), axes.T):
        top.set_title(title, pad=5)
        scores = values.xs(scenario).loc[:, [f"r2_{tier.lower()}" for tier in TERCILES]]
        baseline = scores.xs(BASELINE, level="method")
        for i, (method, color) in enumerate(METHODS.items()):
            sample = scores.xs(method, level="method")
            top.errorbar(x + (i - 1) * .17, sample.mean(), yerr=sample.sem(), label=method,
                         color=color, linestyle="none", marker="o", ms=3.8, capsize=2, elinewidth=1)
            if method != BASELINE:
                delta = sample - baseline
                bottom.errorbar(x + (i - 1.5) * .23, delta.mean(), yerr=delta.sem(),
                                color=color, linestyle="none", marker="o", ms=3.8,
                                capsize=2, elinewidth=1)
        bottom.axhline(0, color="#64676A", linewidth=.7)
        bottom.set_xticks(x, TERCILES)
        for ax in (top, bottom):
            ax.set_xlim(-.48, 2.48)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E2E5E7", linewidth=.45)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))

    axes[0, 0].set_ylabel("Incremental R²")
    axes[1, 0].set_ylabel("Paired ΔR² vs Stage 2")
    fig.supxlabel("Estimated European ancestry tercile", y=.10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .015))
    save(fig, "validation_admixture_terciles")


def plot_slopes(values):
    fig, ax = plt.subplots(figsize=(7.1, 2.65))
    fig.subplots_adjust(left=.09, right=.985, bottom=.23, top=.83)
    fig.suptitle("Validation calibration slopes", y=.98)
    x = np.arange(len(SCENARIOS))
    for i, (method, color) in enumerate(METHODS.items()):
        slopes = values.xs(method, level="method")["calibration_slope"].groupby(level="scenario")
        ax.errorbar(x + (i - 1) * .16, slopes.mean().loc[list(SCENARIOS)],
                    yerr=slopes.sem().loc[list(SCENARIOS)], color=color, label=method,
                    linestyle="none", marker="o", ms=4.2, capsize=2, elinewidth=1)
    ax.axhline(1, color="#64676A", linewidth=.8, linestyle="--", zorder=1)
    ax.set_ylabel("Observed-on-predicted slope")
    ax.set_xticks(x, list(SCENARIOS.values()))
    ax.set_xlim(-.5, len(x) - .5)
    ax.grid(axis="y", color="#E2E5E7", linewidth=.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3)
    save(fig, "validation_calibration_slopes")


def main():
    with np.load(ROOT / "data" / "common" / "eval_genotypes.npz") as reference:
        profiles = np.stack([reference[f"dosage_{pop}"].mean(axis=0) for pop in REFERENCES])
    rows = []
    for scenario in SCENARIOS:
        for replicate in REPS:
            rows.extend(validation_rows(scenario, replicate, profiles))
        print(f"{scenario}: checked validation replays for {len(REPS)} replicates", flush=True)
    values = pd.DataFrame(rows).set_index(["scenario", "replicate", "method"], verify_integrity=True)
    values.to_csv(STAGE3 / "validation_diagnostics.csv")
    with mpl.rc_context(STYLE):
        plot_terciles(values)
        plot_slopes(values)


if __name__ == "__main__":
    main()
