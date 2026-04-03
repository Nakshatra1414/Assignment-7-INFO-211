"""
iris_visualizations.py
========================
Author: Assignment 7 - Data Visualization
Purpose: Generate three high-quality visualizations of the Fisher's Iris dataset
         to illustrate morphological differences between species:
         Iris setosa, Iris versicolor, and Iris virginica.

Dataset: sklearn's built-in load_iris() — no external download needed.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_iris
from scipy.stats import gaussian_kde

# ─── Global Style ─────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Georgia", "Times New Roman", "DejaVu Serif"],
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "figure.dpi":         150,
})

# Botanical color palette for the three species
COLORS = {
    "setosa":     "#4E9A8A",   # teal-green
    "versicolor": "#C06B3A",   # terracotta
    "virginica":  "#6B5EA8",   # violet
}
SPECIES_NAMES = ["setosa", "versicolor", "virginica"]


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_iris_dataframe() -> pd.DataFrame:
    """
    Load the Fisher's Iris dataset from sklearn and return as a tidy DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: sepal_length, sepal_width, petal_length, petal_width, species
    """
    raw = load_iris()
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df["species"] = [SPECIES_NAMES[t] for t in raw.target]
    return df


# ─── Visualization 1: Pairwise Scatter Matrix ────────────────────────────────

def plot_scatter_matrix(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Create a 4×4 pairwise scatter matrix.

    Off-diagonal cells show scatter plots colored by species.
    Diagonal cells show smoothed KDE density curves for each species.
    Together they reveal which feature pairs best separate the three species.

    Parameters
    ----------
    df : pd.DataFrame
        Iris DataFrame produced by load_iris_dataframe().
    save_path : str, optional
        File path to save the figure (PNG). Skips saving if None.
    """
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    labels   = ["Sepal Length (cm)", "Sepal Width (cm)",
                 "Petal Length (cm)", "Petal Width (cm)"]
    n = len(features)

    fig, axes = plt.subplots(n, n, figsize=(13, 12))
    fig.patch.set_facecolor("#FAFAF7")
    fig.suptitle(
        "Fisher's Iris Dataset — Pairwise Feature Relationships",
        fontsize=16, fontweight="bold", y=1.01, color="#2C2C2C"
    )

    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            ax.set_facecolor("#F4F4F0")

            if row == col:
                # Diagonal: KDE density curves
                for sp in SPECIES_NAMES:
                    vals = df.loc[df["species"] == sp, features[row]].values
                    kde  = gaussian_kde(vals, bw_method=0.4)
                    x    = np.linspace(vals.min() - 0.5, vals.max() + 0.5, 300)
                    ax.plot(x, kde(x), color=COLORS[sp], lw=2.2)
                    ax.fill_between(x, kde(x), alpha=0.18, color=COLORS[sp])
                ax.set_yticks([])
            else:
                # Off-diagonal: colored scatter
                for sp in SPECIES_NAMES:
                    sub = df[df["species"] == sp]
                    ax.scatter(
                        sub[features[col]], sub[features[row]],
                        color=COLORS[sp], alpha=0.65, s=22,
                        edgecolors="white", linewidths=0.4
                    )

            if row == n - 1:
                ax.set_xlabel(labels[col], fontsize=8, color="#444")
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(labels[row], fontsize=8, color="#444")
            else:
                ax.set_yticklabels([])

            ax.tick_params(labelsize=7, colors="#666")
            for sp in ax.spines.values():
                sp.set_color("#DDD")

    handles = [
        mpatches.Patch(color=COLORS[sp], label=f"I. {sp}", alpha=0.85)
        for sp in SPECIES_NAMES
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3,
        fontsize=10, frameon=True, fancybox=True,
        edgecolor="#CCC", bbox_to_anchor=(0.5, -0.02)
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved -> {save_path}")
    plt.show()


# ─── Visualization 2: Violin + Strip Plot ────────────────────────────────────

def plot_violin_strip(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Violin plots with jittered raw data points overlaid.

    Violin width encodes probability density at each measurement value.
    The strip (jittered scatter) shows every individual sample,
    preventing the violin from hiding sample size or outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Iris DataFrame produced by load_iris_dataframe().
    save_path : str, optional
        File path to save the figure (PNG). Skips saving if None.
    """
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    labels   = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=False)
    fig.patch.set_facecolor("#1C1C2B")
    fig.suptitle(
        "Distribution of Iris Features by Species",
        fontsize=15, fontweight="bold", color="white", y=1.02
    )

    positions = [1, 2, 3]

    for feat, label, ax in zip(features, labels, axes):
        ax.set_facecolor("#24243A")
        ax.spines[:].set_color("#444460")
        ax.tick_params(colors="white", labelsize=8)
        ax.set_title(label, color="white", fontsize=10, pad=8)

        data_groups = [df.loc[df["species"] == sp, feat].values
                       for sp in SPECIES_NAMES]

        parts = ax.violinplot(
            data_groups, positions=positions,
            showmedians=True, showextrema=False, widths=0.7
        )
        for body, sp in zip(parts["bodies"], SPECIES_NAMES):
            body.set_facecolor(COLORS[sp])
            body.set_edgecolor("white")
            body.set_alpha(0.75)
            body.set_linewidth(0.8)
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(1.8)

        # Jittered strip overlay
        rng = np.random.default_rng(42)
        for pos, sp, vals in zip(positions, SPECIES_NAMES, data_groups):
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jitter, vals,
                color=COLORS[sp], s=12, alpha=0.6,
                edgecolors="white", linewidths=0.3, zorder=3
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(
            [f"I.\n{sp[:4]}." for sp in SPECIES_NAMES],
            fontsize=8, color="white"
        )
        ax.set_ylabel("cm", color="#AAAACC", fontsize=8)
        ax.grid(axis="y", color="#333355", linestyle="--", alpha=0.5)

    handles = [
        mpatches.Patch(color=COLORS[sp], label=f"Iris {sp}", alpha=0.85)
        for sp in SPECIES_NAMES
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3,
        fontsize=9, frameon=True, fancybox=True,
        facecolor="#1C1C2B", edgecolor="#555575",
        labelcolor="white", bbox_to_anchor=(0.5, -0.04)
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved -> {save_path}")
    plt.show()


# ─── Visualization 3: Radar / Spider Chart ───────────────────────────────────

def plot_radar_chart(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Radar (spider) chart of mean-normalized feature profiles per species.

    Each species' four mean measurements are normalized to [0, 1] relative
    to the global min/max, then plotted as a filled polygon on polar axes.
    The area and shape of each polygon form a distinctive 'fingerprint'
    for each species.

    Parameters
    ----------
    df : pd.DataFrame
        Iris DataFrame produced by load_iris_dataframe().
    save_path : str, optional
        File path to save the figure (PNG). Skips saving if None.
    """
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    display  = ["Sepal\nLength", "Sepal\nWidth", "Petal\nLength", "Petal\nWidth"]
    N = len(features)

    # Min-max normalization across the whole dataset (not per-species)
    norm_df = df.copy()
    for f in features:
        mn, mx = df[f].min(), df[f].max()
        norm_df[f] = (df[f] - mn) / (mx - mn)

    means = {sp: norm_df[norm_df["species"] == sp][features].mean().values
             for sp in SPECIES_NAMES}

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig = plt.figure(figsize=(9, 8))
    fig.patch.set_facecolor("#F7F5F0")
    ax = fig.add_subplot(111, polar=True)
    ax.set_facecolor("#EEEAE2")
    ax.spines["polar"].set_color("#CCC")

    fig.suptitle(
        "Mean Morphological Profile by Species\n(features normalized 0–1)",
        fontsize=14, fontweight="bold", color="#2C2C2C", y=1.03
    )

    for sp in SPECIES_NAMES:
        vals = means[sp].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, color=COLORS[sp], lw=2.5, label=f"I. {sp}")
        ax.fill(angles, vals, color=COLORS[sp], alpha=0.20)
        ax.scatter(angles[:-1], vals[:-1],
                   color=COLORS[sp], s=70, zorder=5,
                   edgecolors="white", linewidths=1.2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(display, fontsize=11, color="#333")
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=8, color="#888")
    ax.yaxis.grid(color="#CCC", linestyle="--", alpha=0.7)
    ax.xaxis.grid(color="#CCC", linestyle="-", alpha=0.4)
    ax.set_rlabel_position(30)

    ax.legend(
        loc="upper right", bbox_to_anchor=(1.32, 1.15),
        fontsize=10, frameon=True, fancybox=True,
        edgecolor="#CCC", facecolor="white"
    )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved -> {save_path}")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    """Entry point: load data, generate and save all three visualizations."""
    import os
    os.makedirs("output", exist_ok=True)   # create output/ folder if it doesn't exist

    print("Loading Iris dataset ...")
    df = load_iris_dataframe()
    print(f"  {len(df)} samples, {df.shape[1]} columns\n")

    print("Visualization 1: Pairwise Scatter Matrix ...")
    plot_scatter_matrix(df, save_path="output/iris_01_scatter_matrix.png")

    print("Visualization 2: Violin + Strip Plots ...")
    plot_violin_strip(df, save_path="output/iris_02_violin_strip.png")

    print("Visualization 3: Radar / Spider Chart ...")
    plot_radar_chart(df, save_path="output/iris_03_radar_chart.png")

    print("\nAll Iris visualizations complete.")


if __name__ == "__main__":
    main()