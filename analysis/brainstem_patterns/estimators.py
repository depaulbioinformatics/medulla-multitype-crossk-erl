"""
estimators.py — ordinary Ripley K and bivariate cross-K in a 3D cuboid.

    ordinary_k  K(t) for one population (same-type neighbours)
    cross_k     K12(t) for two populations (type-2 neighbours of type-1)

Both use V / n² (RipleyGUI convention) and optional Monte Carlo edge
weights e_i(t) = fraction of the radius-t ball that sits inside the window.
The homogeneous independence / CSR baseline is v(t) = (4/3) π t³.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .windows import Cuboid


def ball_volume(radius: np.ndarray | float) -> np.ndarray | float:
    """Homogeneous independence / CSR baseline: (4/3) π t³."""
    radius = np.asarray(radius, dtype=float)
    return (4.0 / 3.0) * np.pi * np.power(radius, 3)


# Edge correction: Monte Carlo fraction of the ball inside the window
def _unit_ball_samples(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    # Uniform in the unit ball: random direction times r^(1/3).
    direction = rng.normal(size=(n_samples, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = rng.random(n_samples) ** (1.0 / 3.0)
    return direction * radius[:, None]


def sphere_fraction_inside(
    centres: np.ndarray,
    radius: float,
    window: Cuboid,
    unit_ball_samples: np.ndarray,
) -> np.ndarray:
    """Monte Carlo estimate of vol(ball ∩ window) / vol(ball) at each centre."""
    if radius <= 0:
        return np.ones(len(centres))
    sample_points = centres[:, None, :] + radius * unit_ball_samples[None, :, :]
    inside = window.contains(sample_points.reshape(-1, 3)).reshape(len(centres), -1)
    fraction_inside = inside.mean(axis=1)
    return np.clip(fraction_inside, 1e-12, 1.0)  # avoid 1/e_i = inf


def precompute_focal_edge_weights(
    focal_coords: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    n_mc: int = 2500,
    seed: int = 42,
) -> np.ndarray:
    """Estimated in-window ball fractions, one per radius and focal point.

    The returned array has shape (n_distances, n_focal). The cross-K
    estimator divides each focal point's neighbour count by its fraction.
    """
    rng = np.random.default_rng(seed)
    unit_ball_samples = _unit_ball_samples(n_mc, rng)
    focal_coords = np.asarray(focal_coords, dtype=float)
    return np.stack(
        [
            sphere_fraction_inside(focal_coords, float(radius), window, unit_ball_samples)
            for radius in distances
        ]
    )


def ordinary_k(
    coordinates: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    edge: bool = True,
    n_mc: int = 2500,
    seed: int = 42,
) -> np.ndarray:
    """
    Univariate K̂(t) = (V / n²) Σ_{i≠j} 1[D_ij ≤ t] / e_i(t).

    Self-pairs are excluded. Edge weights e_i(t) are the observable
    fraction of the radius-t sphere centred at i.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    n_points = len(coordinates)
    if n_points < 2:
        return np.full(len(distances), np.nan)

    pairwise_distances = cdist(coordinates, coordinates)
    np.fill_diagonal(pairwise_distances, np.inf)  # drop i = i

    rng = np.random.default_rng(seed)
    unit_ball_samples = _unit_ball_samples(n_mc, rng) if edge else None
    k_values = np.empty(len(distances))

    for t_index, radius in enumerate(np.asarray(distances, dtype=float)):
        neighbour_counts = (pairwise_distances <= radius).sum(axis=1).astype(float)
        if edge:
            edge_weight = sphere_fraction_inside(
                coordinates, float(radius), window, unit_ball_samples
            )
            edge_weighted_count = np.sum(neighbour_counts / edge_weight)
        else:
            edge_weighted_count = neighbour_counts.sum()
        # RipleyGUI uses n², not n(n-1)
        k_values[t_index] = window.volume * edge_weighted_count / (n_points * n_points)

    return k_values


def cross_k(
    focal_coords: np.ndarray,
    neighbour_coords: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    edge: bool = True,
    n_mc: int = 2500,
    seed: int = 42,
    focal_edge_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Cross-K K̂₁₂(t) = (V / (n_focal n_neighbour)) Σ_i Σ_j 1[D_ij ≤ t] / e_i(t).

    For each point in population 1 (the focal population), count nearby
    points in population 2 (the neighbour population). The populations
    have different labels, so there is no same-cell pair to remove.

    focal_edge_weights contains the estimated fraction of each focal
    point's radius-t ball inside the cuboid, with shape
    (n_distances, n_focal). Supply these fractions to reuse them instead
    of estimating them again. In a toroidal-shift test, only population 2
    moves, so the focal fractions are the same for every shifted curve.
    """
    focal_coords = np.asarray(focal_coords, dtype=float)
    neighbour_coords = np.asarray(neighbour_coords, dtype=float)
    n_focal = len(focal_coords)
    n_neighbour = len(neighbour_coords)
    if n_focal == 0 or n_neighbour == 0:
        return np.full(len(distances), np.nan)

    pairwise_distances = cdist(focal_coords, neighbour_coords)
    distances = np.asarray(distances, dtype=float)

    if focal_edge_weights is None and edge:
        rng = np.random.default_rng(seed)
        unit_ball_samples = _unit_ball_samples(n_mc, rng)
        focal_edge_weights = np.stack(
            [
                sphere_fraction_inside(focal_coords, float(radius), window, unit_ball_samples)
                for radius in distances
            ]
        )

    k_cross_values = np.empty(len(distances))
    for t_index, radius in enumerate(distances):
        neighbour_counts = (pairwise_distances <= radius).sum(axis=1).astype(float)
        if edge:
            edge_weighted_count = np.sum(neighbour_counts / focal_edge_weights[t_index])
        else:
            edge_weighted_count = neighbour_counts.sum()
        k_cross_values[t_index] = (
            window.volume * edge_weighted_count / (n_focal * n_neighbour)
        )

    return k_cross_values
