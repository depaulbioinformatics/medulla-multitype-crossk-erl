"""Extreme rank length scores, p-values, and global envelopes for curve tests.

The observed curve and simulated curves are ranked together at each radius.
Ties receive midranks; sorted two-sided rank vectors determine the ERL scores.
Pointwise 2.5% and 97.5% bands are descriptive summaries, not a global test.
"""

from __future__ import annotations

import numpy as np

from .estimators import ball_volume
from .null_compare import LABEL_SEED_OFFSET
from .nulls import random_label_envelope, random_shift_envelope
from .windows import Cuboid


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Midrank of each value. Ties share the average of their positions."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def extreme_rank_length_scores(pointwise_ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Sort each curve's ranks from most extreme to least extreme, then
    assign the average lexicographic rank divided by the number of curves.

    A smaller score is more extreme.
    """
    sorted_rank_vectors = np.sort(np.asarray(pointwise_ranks, dtype=float), axis=1)
    ordering = sorted(range(len(sorted_rank_vectors)), key=lambda index: tuple(sorted_rank_vectors[index]))
    scores = np.empty(len(sorted_rank_vectors), dtype=float)
    start = 0
    while start < len(ordering):
        stop = start + 1
        while stop < len(ordering) and np.array_equal(
            sorted_rank_vectors[ordering[stop]], sorted_rank_vectors[ordering[start]]
        ):
            stop += 1
        scores[ordering[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return sorted_rank_vectors, scores / len(sorted_rank_vectors)


def extreme_rank_length_envelope(
    observed_curve: np.ndarray,
    simulated_curves: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """
    Two-sided Extreme Rank Length test of one observed curve against
    the simulated curves.

    The observed curve is row 0. Ranks at each distance use the observed
    curve and the simulations together. The global p-value is the ERL
    score of the observed curve. The tie-aware interval is the proportion
    of scores strictly below that score, and the proportion at or below it.
    """
    observed_curve = np.asarray(observed_curve, dtype=float)
    simulated_curves = np.asarray(simulated_curves, dtype=float)
    curves = np.vstack([observed_curve, simulated_curves])
    number_of_curves = len(curves)
    pointwise_ranks = np.empty_like(curves, dtype=float)
    for distance_index in range(curves.shape[1]):
        ranks = average_ranks(curves[:, distance_index])
        pointwise_ranks[:, distance_index] = np.minimum(ranks, number_of_curves + 1 - ranks)

    sorted_rank_vectors, extreme_rank_length_score = extreme_rank_length_scores(pointwise_ranks)
    observed_score = float(extreme_rank_length_score[0])
    strict_tail_proportion = float(np.mean(extreme_rank_length_score < observed_score))
    tied_tail_proportion = float(np.mean(extreme_rank_length_score <= observed_score))
    critical_score = float(np.quantile(extreme_rank_length_score, alpha, method="higher"))
    retained_simulations = extreme_rank_length_score[1:] >= critical_score
    if np.any(retained_simulations):
        lower_global_band = np.min(simulated_curves[retained_simulations], axis=0)
        upper_global_band = np.max(simulated_curves[retained_simulations], axis=0)
    else:
        lower_global_band = np.full(curves.shape[1], np.nan)
        upper_global_band = np.full(curves.shape[1], np.nan)

    critical_index = int(np.flatnonzero(extreme_rank_length_score == critical_score)[0])
    return {
        "observed_erl": sorted_rank_vectors[0],
        "critical_erl": sorted_rank_vectors[critical_index],
        "erl_p_value": observed_score,
        "p_interval_lower": strict_tail_proportion,
        "p_interval_upper": tied_tail_proportion,
        "global_p_value": observed_score,
        "global_rejection": bool(observed_score <= alpha),
        "pointwise_ranks": pointwise_ranks[0],
        "lower_global_band": lower_global_band,
        "upper_global_band": upper_global_band,
        "n_simulations": len(simulated_curves),
        "n_retained": int(np.sum(retained_simulations)),
    }


def _pointwise_band_counts(
    observed_curve: np.ndarray, simulated_curves: np.ndarray
) -> dict[str, np.ndarray | int]:
    """Pointwise 2.5% and 97.5% quantiles of the simulations, and crossing counts."""
    lower_band = np.quantile(simulated_curves, 0.025, axis=0)
    upper_band = np.quantile(simulated_curves, 0.975, axis=0)
    return {
        "lower_band": lower_band,
        "upper_band": upper_band,
        "n_below": int(np.sum(observed_curve < lower_band)),
        "n_above": int(np.sum(observed_curve > upper_band)),
    }


def run_erl_experiment(
    focal_coordinates: np.ndarray,
    neighbour_coordinates: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    null_model: str,
    n_simulations: int = 999,
    seed: int = 42,
    edge_sample_count: int = 500,
    alpha: float = 0.05,
    observed_curve: np.ndarray | None = None,
) -> dict:
    """
    One null distribution, then the Extreme Rank Length test.

    null_model is "random_shift" or "random_label". The two simulation
    sets are never pooled.

    Random labelling uses seed + LABEL_SEED_OFFSET. The controlled-experiment
    scripts use the same offset to keep the model randomizations separate.

    If observed_curve is omitted, the curve returned by the null function
    is the observed curve. Pass the random-shift observed curve into the
    random-label call when both tests must use one estimate of Delta K.
    """
    if null_model == "random_shift":
        envelope = random_shift_envelope(
            focal_coordinates,
            neighbour_coordinates,
            distances,
            window,
            n_shifts=n_simulations,
            seed=seed,
            edge=True,
            n_mc=edge_sample_count,
        )
        null_seed = seed
    elif null_model == "random_label":
        envelope = random_label_envelope(
            focal_coordinates,
            neighbour_coordinates,
            distances,
            window,
            n_perms=n_simulations,
            seed=seed + LABEL_SEED_OFFSET,
            edge=True,
            n_mc=edge_sample_count,
        )
        null_seed = seed + LABEL_SEED_OFFSET
    else:
        raise ValueError("null_model must be 'random_shift' or 'random_label'.")

    if observed_curve is None:
        observed_curve = np.asarray(envelope["observed"], dtype=float)
    else:
        observed_curve = np.asarray(observed_curve, dtype=float)

    simulated_curves = np.asarray(envelope["sims"], dtype=float)
    if simulated_curves.shape != (n_simulations, len(distances)):
        raise RuntimeError(
            f"{null_model} returned simulations of shape {simulated_curves.shape}, "
            f"expected {(n_simulations, len(distances))}."
        )

    pointwise = _pointwise_band_counts(observed_curve, simulated_curves)
    erl_result = extreme_rank_length_envelope(observed_curve, simulated_curves, alpha=alpha)
    centred_curve = observed_curve - ball_volume(distances)
    return {
        "null_model": null_model,
        "observed_curve": observed_curve,
        "simulated_curves": simulated_curves,
        "pointwise_lower": pointwise["lower_band"],
        "pointwise_upper": pointwise["upper_band"],
        "pointwise_below_count": pointwise["n_below"],
        "pointwise_above_count": pointwise["n_above"],
        "erl_p": float(erl_result["erl_p_value"]),
        "erl_p_lower": float(erl_result["p_interval_lower"]),
        "erl_p_upper": float(erl_result["p_interval_upper"]),
        "erl_reject_005": bool(erl_result["global_rejection"]),
        "lower_global_band": erl_result["lower_global_band"],
        "upper_global_band": erl_result["upper_global_band"],
        "mean_delta_k": float(centred_curve.mean()),
        "n_simulations": n_simulations,
        "seed": int(null_seed),
        "edge_sample_count": edge_sample_count,
        "alpha": alpha,
        "erl_result": erl_result,
    }
