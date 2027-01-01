"""
toys.py — synthetic 3D point patterns with a known spatial relationship.

Each ToyPair holds two coordinate arrays and the
shared cuboid. Cases:

    strong_overlap          two Gaussian blobs, same centre
    separated               two blobs in opposite corners
    independent             two uniform (CSR) samples
    partial_overlap         blobs offset by ~1 σ
    clustered_colocated     same blob generator, same centre
    clustered_independent   same blob generator, far centres
    center_and_shell        compact core A, surrounding shell B (exclusion)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .windows import Cuboid


# Design radii for the center-and-shell toy (same units as the cube).
CENTER_SHELL_DESIGN = {
    "core_sigma": 0.38,
    "shell_inner": 1.70,
    "shell_outer": 2.75,
    "min_clearance": 1.20,
}

# t-grid slices for scoring (not for generating points).
# shell_wall = designed shell radius; box_edge = largest t, near t_max.
SHELL_WALL_T_UPPER = 2.1
BOX_EDGE_T_LOWER = 2.2


@dataclass
class ToyPair:
    name: str
    relationship: str
    coords_a: np.ndarray
    coords_b: np.ndarray
    window: Cuboid
    expected: str


def _clip_to_window(
    coordinates: np.ndarray, window: Cuboid, rng: np.random.Generator
) -> np.ndarray:
    """Redraw points that fell outside the cuboid."""
    clipped = coordinates.copy()
    outside_window = ~window.contains(clipped)
    n_attempts = 0
    while np.any(outside_window) and n_attempts < 50:
        n_outside = int(outside_window.sum())
        clipped[outside_window] = rng.uniform(
            window.lower_corner, window.upper_corner, size=(n_outside, 3)
        )
        outside_window = ~window.contains(clipped)
        n_attempts += 1
    return clipped[window.contains(clipped)]


def spherical_shell(
    centre: np.ndarray,
    n_points: int,
    r_inner: float,
    r_outer: float,
    window: Cuboid,
    rng: np.random.Generator,
    *,
    occupied: np.ndarray | None = None,
    min_clearance: float = 0.0,
) -> np.ndarray:
    """Points in a spherical shell around centre, clipped to the cuboid.

    If occupied and min_clearance are set, drop points that sit inside
    another population's occupied region.
    """
    n_try = max(n_points * 12, n_points + 50)
    direction = rng.normal(size=(n_try, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = rng.uniform(r_inner, r_outer, size=n_try)
    coordinates = centre + direction * radius[:, None]
    inside_window = window.contains(coordinates)
    coordinates = coordinates[inside_window]
    distance_from_centre = np.linalg.norm(coordinates - centre, axis=1)
    in_shell = (distance_from_centre >= r_inner) & (distance_from_centre <= r_outer)
    coordinates = coordinates[in_shell]
    if occupied is not None and min_clearance > 0 and len(coordinates) > 0:
        nearest_occupied = cdist(coordinates, occupied).min(axis=1)
        coordinates = coordinates[nearest_occupied >= min_clearance]
    if len(coordinates) < n_points:
        raise RuntimeError(
            f"spherical_shell produced {len(coordinates)} points, need {n_points}"
        )
    return coordinates[:n_points]


def clustered_blob(
    centre: np.ndarray,
    n_points: int,
    sigma: float,
    window: Cuboid,
    rng: np.random.Generator,
) -> np.ndarray:
    """Gaussian cluster around a centre (internally aggregated)."""
    coordinates = rng.normal(loc=centre, scale=sigma, size=(n_points, 3))
    return _clip_to_window(coordinates, window, rng)


def make_toy_suite(
    *,
    n_points: int = 80,
    sigma: float = 0.55,
    box: float = 10.0,
    seed: int = 42,
) -> list[ToyPair]:
    rng = np.random.default_rng(seed)
    window = Cuboid.cube(0.0, box)
    centre = np.array([box / 2, box / 2, box / 2])
    near_origin = np.array([0.22 * box, 0.22 * box, 0.22 * box])
    far_corner = np.array([0.78 * box, 0.78 * box, 0.78 * box])
    offset_centre = centre + np.array([1.15 * sigma, 0.35 * sigma, 0.0])

    overlap_a = clustered_blob(centre, n_points, sigma, window, rng)
    overlap_b = clustered_blob(centre, n_points, sigma, window, rng)

    separated_a = clustered_blob(near_origin, n_points, sigma, window, rng)
    separated_b = clustered_blob(far_corner, n_points, sigma, window, rng)

    # Homogeneous CSR: uniform in the box, not a Gaussian blob.
    csr_a = rng.uniform(window.lower_corner, window.upper_corner, size=(n_points, 3))
    csr_b = rng.uniform(window.lower_corner, window.upper_corner, size=(n_points, 3))

    partial_a = clustered_blob(centre, n_points, sigma, window, rng)
    partial_b = clustered_blob(offset_centre, n_points, sigma, window, rng)

    # Same blob generator; only population B's centre changes.
    clustered_a = clustered_blob(centre, n_points, sigma, window, rng)
    clustered_same_centre = clustered_blob(centre, n_points, sigma, window, rng)
    clustered_far = clustered_blob(far_corner, n_points, sigma, window, rng)

    # Compact core A; B on a shell that does not enter A's occupied region.
    center_a = clustered_blob(
        centre, n_points, CENTER_SHELL_DESIGN["core_sigma"], window, rng
    )
    shell_b = spherical_shell(
        centre,
        n_points,
        CENTER_SHELL_DESIGN["shell_inner"],
        CENTER_SHELL_DESIGN["shell_outer"],
        window,
        rng,
        occupied=center_a,
        min_clearance=CENTER_SHELL_DESIGN["min_clearance"],
    )

    return [
        ToyPair("strong_overlap", "strongly overlapping", overlap_a, overlap_b, window, ""),
        ToyPair("separated", "clearly separated", separated_a, separated_b, window, ""),
        ToyPair("independent", "two CSR samples", csr_a, csr_b, window, ""),
        ToyPair("partial_overlap", "partially overlapping", partial_a, partial_b, window, ""),
        ToyPair(
            "clustered_colocated",
            "both clustered, same centre",
            clustered_a,
            clustered_same_centre,
            window,
            "",
        ),
        ToyPair(
            "clustered_independent",
            "both clustered, distant centres",
            clustered_a,
            clustered_far,
            window,
            "",
        ),
        ToyPair(
            "center_and_shell",
            "compact core A, surrounding shell B",
            center_a,
            shell_b,
            window,
            "",
        ),
    ]


def shell_geometry_report(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    window: Cuboid,
) -> dict:
    """Radii and occupancy counts from the generated coordinates."""
    centre = 0.5 * (window.lower_corner + window.upper_corner)
    radius_a = np.linalg.norm(coords_a - centre, axis=1)
    radius_b = np.linalg.norm(coords_b - centre, axis=1)
    nearest_b_to_a = cdist(coords_b, coords_a).min(axis=1)
    core_radius = float(radius_a.max())
    shell_inner_observed = float(radius_b.min())
    shell_outer_observed = float(radius_b.max())
    design_inner = CENTER_SHELL_DESIGN["shell_inner"]
    design_clearance = CENTER_SHELL_DESIGN["min_clearance"]
    return {
        "n_a": int(len(coords_a)),
        "n_b": int(len(coords_b)),
        "design_shell_inner": design_inner,
        "design_shell_outer": CENTER_SHELL_DESIGN["shell_outer"],
        "design_min_clearance": design_clearance,
        "core_radius_max": core_radius,
        "shell_inner_min": shell_inner_observed,
        "shell_outer_max": shell_outer_observed,
        "gap_shell_minus_core": shell_inner_observed - core_radius,
        "min_distance_b_to_a": float(nearest_b_to_a.min()),
        "n_b_inside_core_radius": int(np.sum(radius_b < core_radius)),
        "n_b_inside_design_inner": int(np.sum(radius_b < design_inner)),
        "n_b_inside_clearance": int(np.sum(nearest_b_to_a < design_clearance)),
    }


def tiny_example_points() -> dict[str, np.ndarray]:
    """A = tight trio, B = on top of A, C = far corner, D = tight trio at C."""
    points_a = np.array([[4.0, 4.0, 4.0], [5.0, 4.0, 4.0], [4.0, 5.0, 4.0]])
    points_b = np.array([[4.2, 4.2, 4.1], [5.1, 4.1, 4.0]])
    points_c = np.array([[9.0, 9.0, 9.0], [10.0, 9.0, 9.0]])
    points_d = np.array([[9.0, 9.0, 9.0], [9.2, 9.1, 9.0], [8.9, 9.3, 9.1]])
    return {"A": points_a, "B": points_b, "C": points_c, "D": points_d}
