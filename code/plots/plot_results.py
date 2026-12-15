"""Build the Stage 2 figures and the full-size BLocPRS comparison.

Run with python code/plots/plot_results.py from the PRSAgents root.
Curves and bars show means ± one standard error across matched replicates.
Gate panels pool the same validation individuals for all five experts.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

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


def read_gates():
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
        frames.append(df)
    # Draw in a common shuffled order so the last replicate does not dominate.
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=0)


def gate_weights():
    data = read_gates()
    fig, axes = plt.subplots(1, 5, sharex=True, sharey=True, figsize=(7.1, 2.05))
    fig.subplots_adjust(left=.068, right=.892, top=.748, bottom=.24, wspace=.12)
    fig.suptitle("MoEPRS gate weights under ancestry-dependent effects", y=.985)
    cmap = LinearSegmentedColormap.from_list("weight", [
        (0, "#E4F5EF"), (.16, "#83D5C2"), (.32, "#239D9D"), (.56, "#325E99"), (1, "#301B60")
    ])
    for ax, expert in zip(axes, EXPERTS):
        dots = ax.scatter(data.PC1, data.PC2, c=data[f"{expert}_viprs"], s=.9,
                          cmap=cmap, vmin=0, vmax=1, linewidths=0)
        ax.set_title(expert, pad=4)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2, 4])
        ax.set_xlim(-3.85, 2.65)
        ax.set_ylim(-3.15, 4.25)
    fig.supxlabel("PC1", x=.48, y=.015)
    fig.supylabel("PC2", x=.006, y=.49)
    bar = fig.colorbar(dots, cax=fig.add_axes([.912, .24, .012, .508]))
    bar.set_label("Gate weight", labelpad=3)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    save(fig, "gate_weights")


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        learning_curves()
        model_comparison()
        gate_weights()
