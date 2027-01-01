"""
windows.py — observation cuboid and the t_max rule.

K and K12 are only defined inside a finite window. This module stores
that box, tests whether a point is inside it, wraps coordinates for the
random-shift null, and builds the distance grid

    t_max = 0.25 * shortest_side
    t     = linspace(t_max / n, t_max, n)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Cuboid:
    """Box from lower_corner to upper_corner (both length-3 arrays)."""

    lower_corner: np.ndarray
    upper_corner: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "lower_corner", np.asarray(self.lower_corner, dtype=float).reshape(3)
        )
        object.__setattr__(
            self, "upper_corner", np.asarray(self.upper_corner, dtype=float).reshape(3)
        )
        if np.any(self.upper_corner <= self.lower_corner):
            raise ValueError("upper_corner must be strictly greater than lower_corner.")

    @property
    def side_lengths(self) -> np.ndarray:
        return self.upper_corner - self.lower_corner

    @property
    def volume(self) -> float:
        return float(np.prod(self.side_lengths))

    @property
    def shortest_side(self) -> float:
        return float(np.min(self.side_lengths))

    def contains(self, coordinates: np.ndarray) -> np.ndarray:
        """True where each point lies inside the closed box."""
        xyz = np.asarray(coordinates, dtype=float)
        return np.all((xyz >= self.lower_corner) & (xyz <= self.upper_corner), axis=-1)

    def wrap(self, coordinates: np.ndarray) -> np.ndarray:
        """Map coordinates back into the box by wrapping on each axis."""
        xyz = np.asarray(coordinates, dtype=float)
        return self.lower_corner + np.mod(xyz - self.lower_corner, self.side_lengths)

    @classmethod
    def from_points(cls, coordinates: np.ndarray, pad: float = 0.0) -> "Cuboid":
        """Axis-aligned bounding box of a point set, optional padding."""
        xyz = np.asarray(coordinates, dtype=float)
        return cls(xyz.min(axis=0) - pad, xyz.max(axis=0) + pad)

    @classmethod
    def cube(cls, lower: float, upper: float) -> "Cuboid":
        return cls(np.full(3, lower), np.full(3, upper))


def t_max(window: Cuboid, fraction: float = 0.25) -> float:
    # Do not evaluate K past this fraction of the shortest box side.
    return fraction * window.shortest_side


def t_grid(window: Cuboid, n_distances: int = 25, fraction: float = 0.25) -> np.ndarray:
    """Evenly spaced distances from t_max/n to t_max (excludes t = 0)."""
    max_distance = t_max(window, fraction)
    return np.linspace(max_distance / n_distances, max_distance, n_distances)
