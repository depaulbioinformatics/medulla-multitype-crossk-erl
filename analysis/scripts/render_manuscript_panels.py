"""Render controlled, increment, and calibration figures from numerical outputs."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures/manuscript"
os.environ["MPLCONFIGDIR"] = str(OUT / ".matplotlib_cache")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CONTROLLED = ROOT / "results/controlled/single_realization/full_all_12_seed_42"
INCREMENTS = ROOT / "results/neuronal/curve_components/bh_selected_increments.csv"
NEURONAL_CURVES = ROOT / "results/neuronal/inference/arrays/all_pairs_curves_envelopes_v2_M999.npz"
CALIBRATION = ROOT / "results/calibration/uniform_construction/uniform_calibration_summary.csv"
BLUE, ORANGE, NAVY = "#1f77b4", "#d95f02", "#223f59"


def save(fig: plt.Figure, filename: str) -> None:
    destination = OUT / filename
    fig.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(destination)


def configuration_grid(names: tuple[str, ...], rows: int, title: str,
                       destination: Path) -> None:
    fig = plt.figure(figsize=(10, 11 if rows == 4 else 6.5))
    for index, name in enumerate(names, start=1):
        with np.load(CONTROLLED / f"{name}_curves.npz") as case:
            a, b = case["coords_a"], case["coords_b"]
            lower, upper = case["window_lower"], case["window_upper"]
        if a.shape != (80, 3) or b.shape != (80, 3):
            raise ValueError(f"Unexpected point counts in {name}")
        ax = fig.add_subplot(rows, 2, index, projection="3d")
        ax.scatter(*a.T, s=8, color=BLUE, alpha=.7, label="A (n=80)")
        ax.scatter(*b.T, s=8, color=ORANGE, alpha=.7, label="B (n=80)")
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
               zlim=(lower[2], upper[2]), xlabel="x", ylabel="y", zlabel="z")
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(name.replace("_", " "))
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, .975))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(destination)


def controlled_configurations() -> None:
    main_names = ("independent", "clustered_colocated", "clustered_independent", "separated",
                  "center_and_shell", "unequal_spread", "multilobe_between", "multilobe_separated")
    additional_names = ("strong_overlap", "partial_overlap",
                        "multilobe_in_one_lobe", "multilobe_beside")
    if len(set(main_names + additional_names)) != 12:
        raise ValueError("Expected 12 distinct controlled configurations")
    configuration_grid(main_names, 4, "Controlled three-dimensional point configurations",
                       OUT / "Figure3_Controlled_3D_Configurations.png")
    configuration_grid(additional_names, 2, "Four additional controlled configurations",
                       ROOT / "results/figures/supplementary/FigureS1_Additional_Controlled_Configurations.png")


def adjacent_radius_components() -> None:
    table = pd.read_csv(INCREMENTS)
    part = table.loc[table.cluster_A.eq(103) & table.cluster_B.eq(137)].sort_values("left_mm")
    if len(part) != 19 or np.max(np.abs(part.delta_count + part.delta_edge +
                                      part.delta_reference - part.delta_centered)) > 1e-12:
        raise ValueError("Pair 103→137 increment identity failed")
    with np.load(NEURONAL_CURVES) as curves:
        hit = np.flatnonzero((curves["cluster_A"] == 103) & (curves["cluster_B"] == 137))
        if len(hit) != 1:
            raise ValueError("Pair 103→137 curve is missing or duplicated")
        radii, centered = curves["radii"], curves["centered"][hit[0]]
    if np.max(np.abs(np.diff(centered) - part.delta_centered)) > 1e-12:
        raise ValueError("Saved curve and increment results disagree")
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    axes[0].plot(radii, centered, color=NAVY)
    axes[0].set(ylabel="centred cross-$K$ (mm$^3$)", title="Pair 103→137")
    x = part.right_mm.to_numpy(float)
    for column, color, label in (("delta_count", "#007f85", "count"),
                                  ("delta_edge", ORANGE, "edge weight"),
                                  ("delta_reference", "#777777", "negative ball volume"),
                                  ("delta_centered", NAVY, "observed change")):
        axes[1].plot(x, part[column], color=color, label=label)
    axes[1].set(ylabel="adjacent-radius change (mm$^3$)")
    axes[1].legend(frameon=False, ncol=2, fontsize=8)
    for column, color, label in (("count_slope", "#007f85", "count"),
                                  ("edge_slope", ORANGE, "edge weight"),
                                  ("reference_slope", "#777777", "negative ball volume"),
                                  ("centered_slope", NAVY, "observed slope")):
        axes[2].plot(x, part[column], color=color, label=label)
    axes[2].set(xlabel="radius interval right endpoint (mm)", ylabel="change / radius (mm$^2$)")
    axes[2].legend(frameon=False, ncol=2, fontsize=8)
    for ax in axes:
        ax.axhline(0, color=".7", lw=.7)
        ax.axvline(.1051, color=".5", linestyle=":", lw=.8)
    save(fig, "Figure5_Centred_CrossK_Increment_Components.png")


def uniform_calibration() -> None:
    table = pd.read_csv(CALIBRATION).sort_values("n_A")
    if len(table) != 4 or table.replicates.sum() != 800:
        raise ValueError("Unexpected uniform calibration summary")
    x = np.arange(len(table))
    rate = table.rejection_rate.to_numpy(float)
    lower = table.binomial_95_lower.to_numpy(float)
    upper = table.binomial_95_upper.to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.errorbar(x, rate, yerr=np.vstack((rate - lower, upper - rate)),
                fmt="o", capsize=4, color=BLUE)
    ax.axhline(.05, color=".4", linestyle="--")
    ax.set(xticks=x, xticklabels=[f"({n}, 80)" for n in table.n_A],
           xlabel="population sizes", ylabel="conservative ERL rejection fraction",
           ylim=(0, .12))
    fig.tight_layout()
    save(fig, "Figure8_Uniform_Null_Calibration.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    controlled_configurations()
    adjacent_radius_components()
    uniform_calibration()


if __name__ == "__main__":
    main()
