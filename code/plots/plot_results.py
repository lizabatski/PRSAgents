"""Build the Stage 2 figures and the full-size BLocPRS comparison.

Run with python code/plots/plot_results.py from the PRSAgents root.
The gate figure needs the v3 release in data/ or a directory given by --data.
Curves and bars show means ± one standard error across matched replicates.
Gate panels pool the same validation individuals for all five experts.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "stage2"
OUT = ROOT / "figures"
REPS = range(10)
SIZES = (250, 500, 1000, 2000)
SCENARIOS = {
    "shared_effects": "Shared effects",
    "ancestry_dependent": "Ancestry-dependent effects",
    "locus_varying": "Locus-varying effects",
    "nonlinear_link": "Nonlinear link",
}
# Distinct markers keep the curves readable in grayscale.
METHODS = {
    "best_single": ("Best single PRS", "#858589", "D", "--"),
    "multiprs": ("MultiPRS", "#468EC4", "s", "-"),
    "genotype_ridge": ("Genotype ridge", "#D48810", "^", "--"),
    "stage2_moe": ("MoEPRS", "#008574", "o", "-"),
}
EXPERTS = ("EUR", "AFR", "EAS", "SAS", "AMR")
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "figure.titlesize": 11,
    "figure.titleweight": "bold", "figure.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#64676A", "axes.linewidth": 0.6,
    "text.color": "#252B32", "xtick.color": "#40454A", "ytick.color": "#40454A",
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white",
}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def read_curves(scenario):
    """Keep each replicate aligned across sizes and methods before averaging."""
    values = np.empty((len(REPS), len(SIZES), len(METHODS)))
    for rep in REPS:
        for i, size in enumerate(SIZES):
            path = DATA / scenario / f"{rep:02d}" / str(size) / "validation_metrics.csv"
            df = pd.read_csv(path).set_index("method", verify_integrity=True)
            if set(df.index) != set(METHODS) or not df.n_train.eq(size).all():
                raise ValueError(f"Unexpected methods or training size in {path}")
            values[rep, i] = df.loc[list(METHODS), "validation_incremental_r2"]
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or nonfinite validation metrics in {scenario}")
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(REPS))


def learning_curves():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.48))
    fig.subplots_adjust(left=.102, right=.985, bottom=.184, top=.865, wspace=.22, hspace=.45)
    fig.suptitle("Learning curves across simulation scenarios", y=.987)
    for letter, ax, (scenario, title) in zip("ABCD", axes.flat, SCENARIOS.items()):
        means, errors = read_curves(scenario)
        ax.set_title(title, pad=6)
        ax.text(-.12, 1.055, letter, transform=ax.transAxes, fontsize=10, weight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES, [f"{size:,}" for size in SIZES])
        ax.set_xlim(220, 2270)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E5E7", linewidth=.45)
        for i, (label, color, marker, line) in enumerate(METHODS.values()):
            y, se = means[:, i], errors[:, i]
            ax.fill_between(SIZES, y - se, y + se, color=color, alpha=.13, lw=0)
            ax.plot(SIZES, y, label=label, color=color, linestyle=line,
                    lw=1.25, marker=marker, ms=4.3, mec="white", mew=.55)
        step = .03 if (means + errors).max() > .12 else .02
        top = np.ceil((means + errors).max() / step) * step
        ax.set_yticks(np.arange(0, top + step / 2, step))
        ax.set_ylim(0, top)
    fig.supylabel("Validation incremental R²", x=.009, y=.525)
    fig.supxlabel("Training sample size", x=.52, y=.089)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(.52, .012), handlelength=2.5, handletextpad=.6)
    save(fig, "learning_curves")


def model_comparison():
    """Compare all five methods at the common training size of 2,000."""
    methods = {key: style[:2] for key, style in METHODS.items()}
    methods["blocprs"] = ("BLocPRS", "#6A51A3")
    path = ROOT / "results" / "blocprs" / "comparison.csv"
    summary = pd.read_csv(path).set_index(["scenario", "method"], verify_integrity=True)
    if not summary.replicates.eq(len(REPS)).all():
        raise ValueError("Expected ten replicates for every method and scenario")

    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    fig.subplots_adjust(left=.098, right=.993, bottom=.225, top=.85)
    fig.suptitle("Model performance across simulation scenarios", y=.98)
    centers = np.arange(len(SCENARIOS))
    spacing = .156
    for i, (method, (label, color)) in enumerate(methods.items()):
        rows = summary.xs(method, level="method").loc[list(SCENARIOS)]
        offset = (i - (len(methods) - 1) / 2) * spacing
        ax.bar(centers + offset, rows.mean_incremental_r2, width=spacing * .91,
               yerr=rows.se_incremental_r2, color=color, label=label,
               error_kw=dict(ecolor="#333842", elinewidth=.75, capsize=2, capthick=.75))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E5E7", linewidth=.45)
    ax.set_ylabel("Validation incremental R²", fontsize=9, labelpad=6)
    ax.set_yticks(np.arange(0, .151, .03))
    ax.set_xlim(-.5, len(centers) - .5)
    ax.set_xticks(centers, list(SCENARIOS.values()))
    ax.tick_params(axis="x", length=0, pad=6)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.49, -.17),
              handlelength=1.25, handletextpad=.5, columnspacing=1.6)
    save(fig, "model_comparison")


def read_gates(data_dir):
    """Join gates and genotypes by replicate and IID in ancestry_dependent.

    Subtract the equally weighted mean of all six reference dosage profiles
    (including NAT) from each genotype and profile. Cosine similarity across
    the 1,000 variants is a descriptive proxy, not an ancestry proportion.
    No gate information or phenotypes enter the similarity calculation.
    """
    with np.load(data_dir / "common" / "eval_genotypes.npz") as ref:
        means = {pop: ref[f"dosage_{pop}"].mean(axis=0) for pop in (*EXPERTS, "NAT")}
    center = np.mean(list(means.values()), axis=0)
    profiles = np.stack([means[pop] for pop in EXPERTS]) - center

    target = data_dir / "ancestry_dependent"
    with np.load(target / "genotypes.npz") as genotypes:
        ids = pd.Index(genotypes["iid"])
        dosage = genotypes["dosage"]
    with np.load(target / "labels.npz") as labels:
        split = labels["split"]
    with np.load(target / "covariates.npz") as covariates:
        names = list(covariates["names"])
        pcs = covariates["C"][:, :, [names.index("PC1"), names.index("PC2")]]


    cols = [f"{expert}_viprs" for expert in EXPERTS]
    frames = []
    for rep in REPS:
        path = DATA / "ancestry_dependent" / f"{rep:02d}" / "2000" / "validation_gate_weights.csv"
        df = pd.read_csv(path)
        weights = df[cols].to_numpy()
        if (len(df) != 800 or not df.iid.is_unique or
                not np.isfinite(df[["PC1", "PC2", *cols]]).all().all() or
                (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1)):
            raise ValueError(f"Invalid gate weights or validation IDs in {path}")
        rows = ids.get_indexer(df.iid)
        if not np.array_equal(np.sort(rows), np.flatnonzero(split[rep] == 1)):
            raise ValueError(f"Validation IDs do not match the release in {path}")
        np.testing.assert_allclose(df[["PC1", "PC2"]], pcs[rep, rows], atol=1e-7)
        df[[f"{expert}_similarity" for expert in EXPERTS]] = cosine_similarity(
            dosage[rep, rows] - center, profiles
        )
        frames.append(df)
    # Draw in a common shuffled order so the last replicate does not dominate.
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=0)


def gate_weights(data_dir):
    data = read_gates(data_dir)
    fig, axes = plt.subplots(2, 5, sharex=True, sharey=True, figsize=(7.1, 3.48))
    fig.subplots_adjust(left=.068, right=.88, top=.846, bottom=.14, wspace=.12, hspace=.18)
    fig.suptitle("Genetic similarity to reference cohorts and MoEPRS gate weights", y=.99)
    similarity = LinearSegmentedColormap.from_list("similarity", [
        (0, "#DD9257"), (1/3, "#EBEFEE"), (.5, "#5BC6B4"),
        (.67, "#178D96"), (.83, "#30538A"), (1, "#301B60")
    ])
    weight = LinearSegmentedColormap.from_list("weight", [
        (0, "#E4F5EF"), (.16, "#83D5C2"), (.32, "#239D9D"), (.56, "#325E99"), (1, "#301B60")
    ])
    scales = [
        ("similarity", similarity, [-.3, 0, .3, .6], "Cosine similarity"),
        ("viprs", weight, [0, .25, .5, .75, 1], "Gate weight"),
    ]
    for ax, expert in zip(axes[0], EXPERTS):
        ax.set_title(expert, pad=4)
    for row, (key, cmap, ticks, label) in zip(axes, scales):
        for ax, expert in zip(row, EXPERTS):
            dots = ax.scatter(data.PC1, data.PC2, c=data[f"{expert}_{key}"], s=.9,
                              cmap=cmap, vmin=ticks[0], vmax=ticks[-1], linewidths=0)
        bounds = row[-1].get_position()
        bar = fig.colorbar(dots, ticks=ticks, cax=fig.add_axes([.9, bounds.y0, .012, bounds.height]))
        bar.set_label(label, labelpad=3)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2)
    axes[0, 0].set(xticks=[-2, 0, 2], yticks=[-2, 0, 2, 4],
                   xlim=(-3.85, 2.65), ylim=(-3.15, 4.25))
    fig.supxlabel("PC1", x=.475, y=.01)
    fig.supylabel("PC2", x=.006, y=.49)
    save(fig, "gate_weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="v3 release directory")
    parser.add_argument("--stage2-results", type=Path, default=DATA, help="Stage 2 sweep results")
    parser.add_argument("--out", type=Path, default=OUT, help="Figure output directory")
    parser.add_argument("--figure", choices=["learning_curves", "model_comparison", "gate_weights"])
    args = parser.parse_args()
    DATA = args.stage2_results
    OUT = args.out
    with mpl.rc_context(STYLE):
        if args.figure in (None, "learning_curves"):
            learning_curves()
        if args.figure in (None, "model_comparison"):
            model_comparison()
        if args.figure in (None, "gate_weights"):
            gate_weights(args.data)
