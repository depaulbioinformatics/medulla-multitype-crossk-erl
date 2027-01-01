"""
direction.py — K_AB vs K_BA and both random-shift directions.

    K_AB  focals = A, neighbours = B  (how B sits around A)
    K_BA  focals = B, neighbours = A  (how A sits around B)

Random shift keeps focals fixed and translates the neighbour set.
So K_AB uses A fixed / shift B, and K_BA uses B fixed / shift A.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scipy.spatial.distance import cdist

from .estimators import ball_volume, cross_k, ordinary_k
from .nulls import random_shift_envelope
from .plot import curve_k12, curve_ordinary, scatter_3d
from .toys import BOX_EDGE_T_LOWER, CENTER_SHELL_DESIGN, SHELL_WALL_T_UPPER
from .windows import Cuboid


# Pointwise 2.5% / 97.5% quantiles of the cuboid-torus random shifts.
ENVELOPE_RULE = """
At each distance t:
  above  if observed K > 97.5% quantile of the shifts
  below  if observed K < 2.5% quantile of the shifts
  inside otherwise

Over a set of t:
  above band         — every t is above
  below band         — every t is below
  inside band        — every t is inside
  partly above band  — at least one t above, none below
  partly below band  — at least one t below, none above
  mixed              — at least one t above and at least one t below

This envelope is a cuboid + toroidal shift. Wrapping a shell on a box
can park shell fragments next to the core and widen the band.
Negative ΔK vs v(t) is descriptive only. Exclusion is claimed only
when the observed curve leaves the band on the hole window.
"""


def envelope_position(
    observed: np.ndarray,
    lower_band: np.ndarray,
    upper_band: np.ndarray,
    distance_mask: np.ndarray | None = None,
) -> str:
    if distance_mask is None:
        distance_mask = np.ones(len(observed), dtype=bool)
    observed_at_t = np.asarray(observed)[distance_mask]
    lower_at_t = np.asarray(lower_band)[distance_mask]
    upper_at_t = np.asarray(upper_band)[distance_mask]
    n_above = int(np.sum(observed_at_t > upper_at_t))
    n_below = int(np.sum(observed_at_t < lower_at_t))
    n_distances = int(distance_mask.sum())
    if n_distances == 0:
        return "undefined"
    if n_above == n_distances:
        return "above band"
    if n_below == n_distances:
        return "below band"
    if n_above == 0 and n_below == 0:
        return "inside band"
    if n_above > 0 and n_below == 0:
        return "partly above band"
    if n_below > 0 and n_above == 0:
        return "partly below band"
    return "mixed"


def shell_scale_windows(
    distances: np.ndarray, geometry: dict
) -> dict[str, np.ndarray]:
    """t slices from the generated geometry.

    hole            t below min |A−B| (empty core)
    clearance_gap   min |A−B| up to min r_B (empty → occupied)
    shell_wall      design inner radius through SHELL_WALL_T_UPPER
                    (the shell itself, not the cuboid edge)
    box_edge        t at or above BOX_EDGE_T_LOWER (near t_max / wrap)
    """
    distance_values = np.asarray(distances, dtype=float)
    hole_upper = geometry["min_distance_b_to_a"]
    clearance_upper = geometry["shell_inner_min"]
    design_inner = CENTER_SHELL_DESIGN["shell_inner"]
    hole_mask = distance_values < hole_upper
    clearance_gap_mask = (distance_values >= hole_upper) & (
        distance_values < clearance_upper
    )
    shell_wall_mask = (distance_values >= design_inner) & (
        distance_values <= SHELL_WALL_T_UPPER
    )
    box_edge_mask = distance_values > SHELL_WALL_T_UPPER
    return {
        "hole": hole_mask,
        "clearance_gap": clearance_gap_mask,
        "shell_wall": shell_wall_mask,
        "box_edge": box_edge_mask,
    }


def summarize_direction(
    *,
    case_name: str,
    direction_label: str,
    shifted_population: str,
    distances: np.ndarray,
    observed: np.ndarray,
    envelope: dict[str, np.ndarray],
    scale_windows: dict[str, np.ndarray] | None = None,
) -> dict:
    independence_volume = ball_volume(distances)
    k_minus_volume = np.asarray(observed) - independence_volume
    summary = {
        "case": case_name,
        "direction": direction_label,
        "shifted_population": shifted_population,
        "full_mean_k_minus_v": float(k_minus_volume.mean()),
        "envelope_full": envelope_position(
            observed, envelope["lower_band"], envelope["upper_band"]
        ),
        "n_t_above": int(np.sum(observed > envelope["upper_band"])),
        "n_t_below": int(np.sum(observed < envelope["lower_band"])),
        "t_above_band": [
            float(radius)
            for radius, is_above in zip(
                distances, np.asarray(observed) > envelope["upper_band"]
            )
            if is_above
        ],
        "t_below_band": [
            float(radius)
            for radius, is_below in zip(
                distances, np.asarray(observed) < envelope["lower_band"]
            )
            if is_below
        ],
    }
    if scale_windows:
        for window_name, distance_mask in scale_windows.items():
            if not np.any(distance_mask):
                summary[f"{window_name}_mean_k_minus_v"] = float("nan")
                summary[f"{window_name}_envelope"] = "undefined"
                continue
            summary[f"{window_name}_mean_k_minus_v"] = float(
                k_minus_volume[distance_mask].mean()
            )
            summary[f"{window_name}_envelope"] = envelope_position(
                observed,
                envelope["lower_band"],
                envelope["upper_band"],
                distance_mask,
            )
    return summary


def scale_table(
    distances: np.ndarray,
    observed: np.ndarray,
    envelope: dict[str, np.ndarray],
) -> list[dict]:
    """One row per t: ΔK, band, and where the observed curve sits."""
    independence_volume = np.asarray(ball_volume(distances), dtype=float)
    observed = np.asarray(observed, dtype=float)
    lower_band = np.asarray(envelope["lower_band"], dtype=float)
    upper_band = np.asarray(envelope["upper_band"], dtype=float)
    simulations = np.asarray(envelope["sims"], dtype=float)
    rows = []
    for distance_index, radius in enumerate(np.asarray(distances, dtype=float)):
        k_minus_volume = float(
            observed[distance_index] - independence_volume[distance_index]
        )
        if observed[distance_index] > upper_band[distance_index]:
            position = "above"
        elif observed[distance_index] < lower_band[distance_index]:
            position = "below"
        else:
            position = "inside"
        n_shifts_at_or_below_observed = int(
            np.sum(simulations[:, distance_index] <= observed[distance_index])
        )
        rows.append(
            {
                "t": float(radius),
                "independence_volume": float(independence_volume[distance_index]),
                "k_cross": float(observed[distance_index]),
                "k_minus_volume": k_minus_volume,
                "lower_band": float(lower_band[distance_index]),
                "upper_band": float(upper_band[distance_index]),
                "position": position,
                "n_shifts_at_or_below_observed": n_shifts_at_or_below_observed,
                "n_shifts": int(simulations.shape[0]),
            }
        )
    return rows


def first_radius_where_delta_k_nonnegative(
    distances: np.ndarray, observed: np.ndarray
) -> float | None:
    """Smallest t with ΔK(t) >= 0, or None if the curve stays negative."""
    k_minus_volume = np.asarray(observed) - ball_volume(distances)
    nonnegative_radii = np.asarray(distances)[k_minus_volume >= 0]
    if len(nonnegative_radii) == 0:
        return None
    return float(nonnegative_radii[0])


def fraction_of_toroidal_shifts_that_keep_core_in_hole(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    window: Cuboid,
    *,
    min_clearance: float,
    n_shifts: int = 99,
    seed: int = 42,
) -> float:
    """Fraction of toroidal shifts of B that still leave every B point
    at least min_clearance from every A point (A still sits in a hole)."""
    rng = np.random.default_rng(seed)
    n_shifts_that_keep_core_in_hole = 0
    for shift_index in range(n_shifts):
        translation = rng.uniform(0.0, window.side_lengths)
        shifted_b = window.wrap(coords_b + translation)
        minimum_distance_shifted_b_to_a = float(cdist(shifted_b, coords_a).min())
        if minimum_distance_shifted_b_to_a >= min_clearance:
            n_shifts_that_keep_core_in_hole += 1
    return n_shifts_that_keep_core_in_hole / n_shifts


def bidirectional_analysis(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    n_shifts: int = 99,
    n_mc: int = 2500,
    seed: int = 42,
    edge: bool = True,
) -> dict:
    """Ordinary K, both cross-K directions, both random-shift envelopes."""
    k_ordinary_a = ordinary_k(
        coords_a, distances, window, edge=edge, n_mc=n_mc, seed=seed
    )
    k_ordinary_b = ordinary_k(
        coords_b, distances, window, edge=edge, n_mc=n_mc, seed=seed
    )
    # A fixed, shift B → envelope for K_AB
    envelope_ab = random_shift_envelope(
        coords_a,
        coords_b,
        distances,
        window,
        n_shifts=n_shifts,
        seed=seed,
        edge=edge,
        n_mc=n_mc,
    )
    # B fixed, shift A → envelope for K_BA
    envelope_ba = random_shift_envelope(
        coords_b,
        coords_a,
        distances,
        window,
        n_shifts=n_shifts,
        seed=seed + 1000,
        edge=edge,
        n_mc=n_mc,
    )
    return {
        "k_ordinary_a": k_ordinary_a,
        "k_ordinary_b": k_ordinary_b,
        "k_ab": envelope_ab["observed"],
        "k_ba": envelope_ba["observed"],
        "envelope_ab": envelope_ab,
        "envelope_ba": envelope_ba,
    }


def save_pair_figures(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    window: Cuboid,
    distances: np.ndarray,
    analysis: dict,
    *,
    figure_dir: Path,
    stem: str,
    scatter_title: str,
    labels: tuple[str, str] = ("A", "B"),
) -> None:
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    scatter_3d(
        coords_a,
        coords_b,
        window,
        scatter_title,
        path=figure_dir / f"{stem}_3d.png",
        labels=labels,
    )
    curve_ordinary(
        distances,
        analysis["k_ordinary_a"],
        analysis["k_ordinary_b"],
        f"ordinary K, {stem}",
        path=figure_dir / f"{stem}_ordinary_k.png",
        labels=labels,
    )
    label_a, label_b = labels
    curve_k12(
        distances,
        analysis["k_ab"],
        f"cross-K {label_a}→{label_b}; {label_a} fixed, shift {label_b}",
        path=figure_dir / f"{stem}_ab_k12.png",
        envelope=analysis["envelope_ab"],
        ylabel=r"$\hat{K}_{AB}(t) - v(t)$",
        series_label=r"$\hat{K}_{AB}-v$",
    )
    curve_k12(
        distances,
        analysis["k_ba"],
        f"cross-K {label_b}→{label_a}; {label_b} fixed, shift {label_a}",
        path=figure_dir / f"{stem}_ba_k12.png",
        envelope=analysis["envelope_ba"],
        ylabel=r"$\hat{K}_{BA}(t) - v(t)$",
        series_label=r"$\hat{K}_{BA}-v$",
    )
