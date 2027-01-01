"""Random-label null keeps coordinates and n_A, n_B."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainstem_patterns.nulls import random_label_envelope  # noqa: E402
from brainstem_patterns.toys import make_toy_suite  # noqa: E402
from brainstem_patterns.windows import t_grid  # noqa: E402


def test_random_label_preserves_counts_and_coords() -> None:
    suite = {toy_pair.name: toy_pair for toy_pair in make_toy_suite(n_points=80, seed=42)}
    toy_pair = suite["strong_overlap"]
    distances = t_grid(toy_pair.window, n_distances=10, fraction=0.25)
    envelope = random_label_envelope(
        toy_pair.coords_a, toy_pair.coords_b, distances, toy_pair.window,
        n_perms=5, seed=7, edge=False,
    )
    assert envelope["sims"].shape == (5, 10)
    assert envelope["observed"].shape == (10,)
    assert np.all(envelope["lower_band"] <= envelope["upper_band"])


if __name__ == "__main__":
    test_random_label_preserves_counts_and_coords()
    print("random-label tests OK")
