"""
nulls.py — envelopes for K12.

    random_shift_envelope  keep both geometries; translate population 2
                           and wrap on the cuboid (Lotwick–Silverman)
    csr_both_envelope      redraw both samples as uniform points of the
                           same size (does not keep blob shape)

    random_label_envelope  keep all coordinates; reshuffle A/B labels
                           (n_A and n_B fixed)

Returned dict keys: observed, sims, lower_band, upper_band.
Bands are pointwise 2.5% / 97.5% quantiles of the simulated curves.
"""

from __future__ import annotations

import numpy as np

from .estimators import cross_k, precompute_focal_edge_weights
from .windows import Cuboid


# Random shift (geometries fixed, relative placement randomised)
def random_shift_envelope(
    focal_coords: np.ndarray,
    neighbour_coords: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    n_shifts: int = 99,
    seed: int = 42,
    edge: bool = True,
    n_mc: int = 2500,
) -> dict[str, np.ndarray]:
    """
    Keep both geometries. Translate population 2 by a random vector and
    wrap on the cuboid. Focals do not move, so edge weights are computed once.
    """
    rng = np.random.default_rng(seed)

    focal_edge_weights = (
        precompute_focal_edge_weights(
            focal_coords, distances, window, n_mc=n_mc, seed=seed
        )
        if edge
        else None
    )

    observed = cross_k(
        focal_coords,
        neighbour_coords,
        distances,
        window,
        edge=edge,
        n_mc=n_mc,
        seed=seed,
        focal_edge_weights=focal_edge_weights,
    )

    simulated_k_cross = np.empty((n_shifts, len(distances)))
    for shift_index in range(n_shifts):
        translation = rng.uniform(0.0, window.side_lengths)
        shifted_neighbours = window.wrap(neighbour_coords + translation)
        simulated_k_cross[shift_index] = cross_k(
            focal_coords,
            shifted_neighbours,
            distances,
            window,
            edge=edge,
            n_mc=n_mc,
            seed=seed,
            focal_edge_weights=focal_edge_weights,
        )

    lower_band = np.quantile(simulated_k_cross, 0.025, axis=0)
    upper_band = np.quantile(simulated_k_cross, 0.975, axis=0)
    return {
        "observed": observed,
        "sims": simulated_k_cross,
        "lower_band": lower_band,
        "upper_band": upper_band,
    }


# CSR of both (contrast: geometries are not preserved)
def csr_both_envelope(
    focal_coords: np.ndarray,
    neighbour_coords: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    n_sims: int = 99,
    seed: int = 42,
    edge: bool = True,
    n_mc: int = 2500,
) -> dict[str, np.ndarray]:
    """
    Replace both patterns with independent uniform points of the same size.
    Does not keep within-pattern geometry.
    """
    rng = np.random.default_rng(seed)
    n_focal = len(focal_coords)
    n_neighbour = len(neighbour_coords)

    observed = cross_k(
        focal_coords, neighbour_coords, distances, window,
        edge=edge, n_mc=n_mc, seed=seed,
    )

    simulated_k_cross = np.empty((n_sims, len(distances)))
    for sim_index in range(n_sims):
        csr_focal = rng.uniform(
            window.lower_corner, window.upper_corner, size=(n_focal, 3)
        )
        csr_neighbour = rng.uniform(
            window.lower_corner, window.upper_corner, size=(n_neighbour, 3)
        )
        simulated_k_cross[sim_index] = cross_k(
            csr_focal,
            csr_neighbour,
            distances,
            window,
            edge=edge,
            n_mc=n_mc,
            seed=seed + sim_index + 1,
        )

    lower_band = np.quantile(simulated_k_cross, 0.025, axis=0)
    upper_band = np.quantile(simulated_k_cross, 0.975, axis=0)
    return {
        "observed": observed,
        "sims": simulated_k_cross,
        "lower_band": lower_band,
        "upper_band": upper_band,
    }


def random_label_envelope(
    focal_coords: np.ndarray,
    neighbour_coords: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    n_perms: int = 99,
    seed: int = 42,
    edge: bool = True,
    n_mc: int = 2500,
) -> dict[str, np.ndarray]:
    """
    Keep every x,y,z fixed. Pool A and B, then reassign labels while
    preserving n_A and n_B. Tests label exchangeability, not relative
    placement of two fixed geometries.

    Focal locations change each permutation, so edge weights are
    recomputed (not reused from the observed focals).
    """
    rng = np.random.default_rng(seed)
    pooled_coords = np.vstack([focal_coords, neighbour_coords])
    n_focal = len(focal_coords)
    n_total = len(pooled_coords)

    observed = cross_k(
        focal_coords,
        neighbour_coords,
        distances,
        window,
        edge=edge,
        n_mc=n_mc,
        seed=seed,
    )

    simulated_k_cross = np.empty((n_perms, len(distances)))
    for perm_index in range(n_perms):
        shuffled_index = rng.permutation(n_total)
        labelled_focal = pooled_coords[shuffled_index[:n_focal]]
        labelled_neighbour = pooled_coords[shuffled_index[n_focal:]]
        simulated_k_cross[perm_index] = cross_k(
            labelled_focal,
            labelled_neighbour,
            distances,
            window,
            edge=edge,
            n_mc=n_mc,
            seed=seed + perm_index + 1,
        )

    lower_band = np.quantile(simulated_k_cross, 0.025, axis=0)
    upper_band = np.quantile(simulated_k_cross, 0.975, axis=0)
    return {
        "observed": observed,
        "sims": simulated_k_cross,
        "lower_band": lower_band,
        "upper_band": upper_band,
    }
