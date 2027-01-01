"""
plot.py — 3D scatter and K-curve figures.

    scatter_3d       two populations in the analysis cuboid
    curve_k12        K12(t) − v(t), optional random-shift band
    curve_ordinary   univariate K(t) − v(t) for both populations

v(t) = (4/3) π t³. The 3D box limits match the estimator window.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from .estimators import ball_volume
from .windows import Cuboid

COLOR_POPULATION_A = "#1f4e79"
COLOR_POPULATION_B = "#c45911"
COLOR_K_CROSS = "#2e75b6"
COLOR_ZERO_LINE = "#888888"
COLOR_SHIFT_BAND = "#2e75b6"
COLOR_LABEL_BAND = "#c45911"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _few_ticks(axis, n_ticks: int = 5) -> None:
    """Limit 2D tick count so labels do not sit on top of each other."""
    axis.xaxis.set_major_locator(MaxNLocator(nbins=n_ticks, prune="both"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=n_ticks, prune="both"))
    axis.tick_params(axis="both", pad=4, length=3.5)
    axis.xaxis.labelpad = 8
    axis.yaxis.labelpad = 8


def _save_and_show(figure, path: Path | None) -> None:
    # Interactive backends display the figure; Agg writes it without opening a window.
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=180, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()


def _few_ticks_3d(axis, n_ticks: int = 3) -> None:
    """Sparse 3D ticks; prune edge labels that collide at the box corners."""
    axis.xaxis.set_major_locator(MaxNLocator(nbins=n_ticks, prune="both"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=n_ticks, prune="both"))
    axis.zaxis.set_major_locator(MaxNLocator(nbins=n_ticks, prune="both"))
    axis.tick_params(axis="x", pad=10, labelsize=8)
    axis.tick_params(axis="y", pad=10, labelsize=8)
    axis.tick_params(axis="z", pad=8, labelsize=8)
    axis.xaxis.labelpad = 14
    axis.yaxis.labelpad = 14
    axis.zaxis.labelpad = 12
    try:
        axis.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def scatter_3d(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    window: Cuboid,
    title: str,
    path: Path | None = None,
    labels: tuple[str, str] = ("A", "B"),
) -> plt.Figure:
    _style()
    figure = plt.figure(figsize=(6.4, 5.4))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(
        coords_a[:, 0], coords_a[:, 1], coords_a[:, 2],
        c=COLOR_POPULATION_A, s=22, alpha=0.8, label=labels[0], depthshade=False,
    )
    axis.scatter(
        coords_b[:, 0], coords_b[:, 1], coords_b[:, 2],
        c=COLOR_POPULATION_B, s=22, alpha=0.8, label=labels[1], depthshade=False,
    )
    axis.set_xlim(window.lower_corner[0], window.upper_corner[0])
    axis.set_ylim(window.lower_corner[1], window.upper_corner[1])
    axis.set_zlim(window.lower_corner[2], window.upper_corner[2])
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("z")
    axis.set_title(title, pad=10)
    axis.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, 1.02))
    axis.view_init(elev=20, azim=-55)
    axis.grid(True, alpha=0.25)
    _few_ticks_3d(axis)
    figure.subplots_adjust(left=0.02, right=0.92, bottom=0.04, top=0.88)
    _save_and_show(figure, path)
    return figure


def curve_k12(
    distances: np.ndarray,
    k_cross: np.ndarray,
    title: str,
    path: Path | None = None,
    envelope: dict | None = None,
    ylabel: str = r"$\hat{K}_{12}(t) - v(t)$",
    series_label: str = r"$\hat{K}_{12}-v$",
    scale_marks: list[tuple[float, str]] | None = None,
) -> plt.Figure:
    _style()
    independence_volume = ball_volume(distances)
    k_cross_minus_volume = k_cross - independence_volume
    figure, axis = plt.subplots(figsize=(6.6, 4.3))
    if envelope is not None:
        axis.fill_between(
            distances,
            envelope["lower_band"] - independence_volume,
            envelope["upper_band"] - independence_volume,
            color=COLOR_K_CROSS,
            alpha=0.16,
            label="random-shift 95% band",
        )
    axis.axhline(0.0, color=COLOR_ZERO_LINE, lw=1.0, ls="--", label=r"$v(t)$")
    if scale_marks:
        mark_colors = ("#6b4c9a", "#b35c00", "#2e7d4f")
        for mark_index, (mark_radius, mark_label) in enumerate(scale_marks):
            axis.axvline(
                mark_radius,
                color=mark_colors[mark_index % len(mark_colors)],
                lw=1.0,
                ls=":",
                label=mark_label,
            )
    axis.plot(
        distances, k_cross_minus_volume,
        color=COLOR_K_CROSS, lw=2.0, marker="o", ms=4,
        markevery=max(1, len(distances) // 8),
        label=series_label,
    )
    axis.set_xlabel("distance t")
    axis.set_ylabel(ylabel)
    axis.set_title(title, pad=8)
    _few_ticks(axis, n_ticks=6)
    axis.legend(frameon=False, loc="best")
    figure.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.88)
    _save_and_show(figure, path)
    return figure


def curve_ordinary(
    distances: np.ndarray,
    k_ordinary_a: np.ndarray,
    k_ordinary_b: np.ndarray,
    title: str,
    path: Path | None = None,
    labels: tuple[str, str] = ("A", "B"),
) -> plt.Figure:
    _style()
    independence_volume = ball_volume(distances)
    figure, axis = plt.subplots(figsize=(6.6, 4.3))
    axis.axhline(0.0, color=COLOR_ZERO_LINE, lw=1.0, ls="--", label=r"$v(t)$")
    axis.plot(
        distances, k_ordinary_a - independence_volume, color=COLOR_POPULATION_A, lw=2.0,
        marker="o", ms=4, markevery=max(1, len(distances) // 8),
        label=fr"{labels[0]}  $\hat{{K}}-v$",
    )
    axis.plot(
        distances, k_ordinary_b - independence_volume, color=COLOR_POPULATION_B, lw=2.0,
        marker="o", ms=4, markevery=max(1, len(distances) // 8),
        label=fr"{labels[1]}  $\hat{{K}}-v$",
    )
    axis.set_xlabel("distance t")
    axis.set_ylabel(r"$\hat{K}(t) - v(t)$")
    axis.set_title(title, pad=8)
    _few_ticks(axis, n_ticks=6)
    axis.legend(frameon=False)
    figure.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.88)
    _save_and_show(figure, path)
    return figure


def curve_two_nulls(
    distances: np.ndarray,
    k_cross: np.ndarray,
    shift_envelope: dict,
    label_envelope: dict,
    title: str,
    path: Path | None = None,
) -> plt.Figure:
    """Observed ΔK with both 95% pointwise envelopes. Markers at t outside either band."""
    _style()
    independence_volume = ball_volume(distances)
    k_minus_volume = np.asarray(k_cross) - independence_volume
    shift_lower = np.asarray(shift_envelope["lower_band"]) - independence_volume
    shift_upper = np.asarray(shift_envelope["upper_band"]) - independence_volume
    label_lower = np.asarray(label_envelope["lower_band"]) - independence_volume
    label_upper = np.asarray(label_envelope["upper_band"]) - independence_volume

    outside_shift = (np.asarray(k_cross) < shift_envelope["lower_band"]) | (
        np.asarray(k_cross) > shift_envelope["upper_band"]
    )
    outside_label = (np.asarray(k_cross) < label_envelope["lower_band"]) | (
        np.asarray(k_cross) > label_envelope["upper_band"]
    )

    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.fill_between(
        distances, shift_lower, shift_upper,
        color=COLOR_SHIFT_BAND, alpha=0.18, label="random-shift 95% band",
    )
    axis.fill_between(
        distances, label_lower, label_upper,
        color=COLOR_LABEL_BAND, alpha=0.14, label="random-label 95% band",
    )
    axis.axhline(0.0, color=COLOR_ZERO_LINE, lw=1.0, ls="--", label=r"$v(t)$")
    axis.plot(
        distances, k_minus_volume,
        color=COLOR_K_CROSS, lw=2.0, marker="o", ms=4,
        markevery=max(1, len(distances) // 8),
        label=r"$\hat{K}_{AB}-v$",
    )
    if np.any(outside_shift):
        axis.scatter(
            distances[outside_shift], k_minus_volume[outside_shift],
            marker="v", s=42, c=COLOR_SHIFT_BAND, zorder=5,
            label="outside shift band",
        )
    if np.any(outside_label):
        axis.scatter(
            distances[outside_label], k_minus_volume[outside_label],
            marker="s", s=28, facecolors="none", edgecolors=COLOR_LABEL_BAND,
            linewidths=1.4, zorder=6,
            label="outside label band",
        )
    axis.set_xlabel("distance t")
    axis.set_ylabel(r"$\hat{K}_{AB}(t) - v(t)$")
    axis.set_title(title, pad=8)
    _few_ticks(axis, n_ticks=6)
    axis.legend(frameon=False, loc="best", fontsize=8)
    figure.subplots_adjust(left=0.15, right=0.97, bottom=0.16, top=0.88)
    _save_and_show(figure, path)
    return figure


def curve_overlap_family(
    distances: np.ndarray,
    named_delta_k: list[tuple[str, np.ndarray]],
    title: str,
    path: Path | None = None,
) -> plt.Figure:
    """Several ΔK(t) curves, one per centroid separation (or placement)."""
    _style()
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.axhline(0.0, color=COLOR_ZERO_LINE, lw=1.0, ls="--", label=r"$v(t)$")
    n_curves = len(named_delta_k)
    cmap = plt.cm.viridis
    for curve_index, (curve_name, k_minus_volume) in enumerate(named_delta_k):
        color = cmap(curve_index / max(n_curves - 1, 1))
        axis.plot(
            distances, k_minus_volume,
            color=color, lw=1.8,
            label=curve_name,
        )
    axis.set_xlabel("distance t")
    axis.set_ylabel(r"$\hat{K}_{AB}(t) - v(t)$")
    axis.set_title(title, pad=8)
    _few_ticks(axis, n_ticks=6)
    axis.legend(frameon=False, loc="best", fontsize=8)
    figure.subplots_adjust(left=0.15, right=0.97, bottom=0.16, top=0.88)
    _save_and_show(figure, path)
    return figure


def curve_outside_counts_vs_separation(
    separations_in_sigma: np.ndarray,
    n_outside_shift: np.ndarray,
    n_outside_label: np.ndarray,
    title: str,
    path: Path | None = None,
    *,
    n_above_shift: np.ndarray | None = None,
    n_below_label: np.ndarray | None = None,
) -> plt.Figure:
    """How many t-bins sit outside each 95% envelope as centroid distance grows."""
    _style()
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.plot(
        separations_in_sigma, n_outside_shift,
        color=COLOR_SHIFT_BAND, lw=2.0, marker="o",
        label="outside random-shift band",
    )
    axis.plot(
        separations_in_sigma, n_outside_label,
        color=COLOR_LABEL_BAND, lw=2.0, marker="s",
        label="outside random-label band",
    )
    if n_above_shift is not None:
        axis.plot(
            separations_in_sigma, n_above_shift,
            color=COLOR_SHIFT_BAND, lw=1.2, ls=":", marker="^",
            label="above shift band",
        )
    if n_below_label is not None:
        axis.plot(
            separations_in_sigma, n_below_label,
            color=COLOR_LABEL_BAND, lw=1.2, ls=":", marker="v",
            label="below label band",
        )
    axis.set_xlabel(r"centroid separation $d/\sigma$")
    axis.set_ylabel("number of $t$ outside 95% envelope")
    axis.set_title(title, pad=8)
    _few_ticks(axis, n_ticks=7)
    axis.legend(frameon=False, loc="best", fontsize=8)
    figure.subplots_adjust(left=0.15, right=0.97, bottom=0.16, top=0.88)
    _save_and_show(figure, path)
    return figure
