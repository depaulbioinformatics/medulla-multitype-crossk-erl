"""
overlap_family.py — controlled Gaussian pairs and multi-lobed A.

Only centroid distance (and optionally sigma_B) changes. Same n, window,
and generator otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimators import ball_volume, cross_k
from .toys import clustered_blob
from .windows import Cuboid


SEPARATIONS_IN_SIGMA = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


@dataclass
class GaussianPair:
    name: str
    separation_in_sigma: float
    coords_a: np.ndarray
    coords_b: np.ndarray
    window: Cuboid
    sigma_a: float
    sigma_b: float


def gaussian_pair_at_separation(
    *,
    separation_in_sigma: float,
    n_points: int = 80,
    sigma_a: float = 0.55,
    sigma_b: float | None = None,
    box: float = 10.0,
    seed: int = 42,
) -> GaussianPair:
    if sigma_b is None:
        sigma_b = sigma_a
    rng = np.random.default_rng(seed)
    window = Cuboid.cube(0.0, box)
    centre_a = np.array([box / 2, box / 2, box / 2])
    offset = np.array([separation_in_sigma * sigma_a, 0.0, 0.0])
    centre_b = centre_a + offset
    coords_a = clustered_blob(centre_a, n_points, sigma_a, window, rng)
    coords_b = clustered_blob(centre_b, n_points, sigma_b, window, rng)
    name = f"d={separation_in_sigma:g}σ"
    if abs(sigma_b - sigma_a) > 1e-12:
        name = f"{name}, σ_B=2σ_A"
    return GaussianPair(
        name=name,
        separation_in_sigma=separation_in_sigma,
        coords_a=coords_a,
        coords_b=coords_b,
        window=window,
        sigma_a=sigma_a,
        sigma_b=sigma_b,
    )


def overlap_family(
    *,
    n_points: int = 80,
    sigma_a: float = 0.55,
    sigma_b: float | None = None,
    box: float = 10.0,
    seed: int = 42,
    separations_in_sigma: tuple[float, ...] = SEPARATIONS_IN_SIGMA,
) -> list[GaussianPair]:
    return [
        gaussian_pair_at_separation(
            separation_in_sigma=separation,
            n_points=n_points,
            sigma_a=sigma_a,
            sigma_b=sigma_b,
            box=box,
            seed=seed,
        )
        for separation in separations_in_sigma
    ]


def family_curve_summary(
    pair: GaussianPair,
    distances: np.ndarray,
    *,
    edge: bool = True,
    n_mc: int = 2500,
    seed: int = 42,
) -> dict:
    k_cross = cross_k(
        pair.coords_a, pair.coords_b, distances, pair.window,
        edge=edge, n_mc=n_mc, seed=seed,
    )
    k_minus_volume = k_cross - ball_volume(distances)
    nonnegative = distances[k_minus_volume >= 0]
    first_nonnegative_t = float(nonnegative[0]) if len(nonnegative) else None
    return {
        "name": pair.name,
        "separation_in_sigma": pair.separation_in_sigma,
        "sigma_a": pair.sigma_a,
        "sigma_b": pair.sigma_b,
        "mean_k_minus_v": float(k_minus_volume.mean()),
        "max_positive_delta_k": float(np.max(k_minus_volume)),
        "max_negative_delta_k": float(np.min(k_minus_volume)),
        "area_under_delta_k": float(np.trapz(k_minus_volume, distances)),
        "first_nonnegative_t": first_nonnegative_t,
        "k_minus_volume": k_minus_volume,
    }


def multi_lobe_a(
    *,
    n_lobes: int = 2,
    n_points: int = 80,
    sigma: float = 0.45,
    box: float = 10.0,
    seed: int = 42,
    lobe_offset: float = 1.6,
) -> tuple[np.ndarray, Cuboid]:
    """A as n_lobes Gaussians sharing one label. Points split as evenly as possible."""
    rng = np.random.default_rng(seed)
    window = Cuboid.cube(0.0, box)
    mid = box / 2
    if n_lobes == 2:
        lobe_centres = [
            np.array([mid - lobe_offset, mid, mid]),
            np.array([mid + lobe_offset, mid, mid]),
        ]
    elif n_lobes == 3:
        lobe_centres = [
            np.array([mid - lobe_offset, mid, mid]),
            np.array([mid + lobe_offset, mid, mid]),
            np.array([mid, mid + lobe_offset, mid]),
        ]
    else:
        raise ValueError("n_lobes must be 2 or 3")
    counts = [n_points // n_lobes] * n_lobes
    counts[0] += n_points - sum(counts)
    parts = [
        clustered_blob(centre, count, sigma, window, rng)
        for centre, count in zip(lobe_centres, counts)
    ]
    return np.vstack(parts), window


def compact_b_at(
    placement: str,
    window: Cuboid,
    *,
    n_points: int = 80,
    sigma: float = 0.45,
    box: float = 10.0,
    seed: int = 43,
    lobe_offset: float = 1.6,
) -> np.ndarray:
    """Place compact B relative to a 2-lobe A along x at ±lobe_offset from mid."""
    rng = np.random.default_rng(seed)
    mid = box / 2
    placements = {
        "between": np.array([mid, mid, mid]),
        "in_one_lobe": np.array([mid - lobe_offset, mid, mid]),
        "beside": np.array([mid, mid + lobe_offset, mid]),
        "separated": np.array([mid, mid - 2.4 * lobe_offset, mid]),
    }
    if placement not in placements:
        raise ValueError(f"unknown placement {placement}")
    return clustered_blob(placements[placement], n_points, sigma, window, rng)
