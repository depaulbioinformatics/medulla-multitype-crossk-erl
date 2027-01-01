"""Check cross-K and ordinary K against a four-population cuboid example.

Window 12³ (V = 1728), t = 1.5, no edge correction:

    K_A = K_D = 1152
    K_AB = 1728
    K_AC = K_AD = 0
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainstem_patterns.estimators import ball_volume, cross_k, ordinary_k  # noqa: E402
from brainstem_patterns.toys import tiny_example_points  # noqa: E402
from brainstem_patterns.windows import Cuboid  # noqa: E402


def test_tiny_example() -> None:
    points = tiny_example_points()
    window = Cuboid.cube(0.0, 12.0)
    distances = np.array([1.5])
    independence_volume = float(ball_volume(1.5))
    assert np.isclose(window.volume, 1728.0)
    assert np.isclose(independence_volume, 4.5 * np.pi)  # 4/3 π (1.5)³

    # No edge correction: all balls of radius 1.5 sit inside the box.
    k_ordinary_a = ordinary_k(points["A"], distances, window, edge=False)
    k_ordinary_d = ordinary_k(points["D"], distances, window, edge=False)
    k_cross_ab = cross_k(points["A"], points["B"], distances, window, edge=False)
    k_cross_ac = cross_k(points["A"], points["C"], distances, window, edge=False)
    k_cross_ad = cross_k(points["A"], points["D"], distances, window, edge=False)

    assert np.isclose(k_ordinary_a[0], 1152.0), k_ordinary_a
    assert np.isclose(k_ordinary_d[0], 1152.0), k_ordinary_d
    assert np.isclose(k_cross_ab[0], 1728.0), k_cross_ab
    assert np.isclose(k_cross_ac[0], 0.0), k_cross_ac
    assert np.isclose(k_cross_ad[0], 0.0), k_cross_ad

    # Interior points, t=1.5: edge correction must not move K_AB.
    k_cross_ab_edged = cross_k(
        points["A"], points["B"], distances, window, edge=True, n_mc=800, seed=0
    )
    assert np.isclose(k_cross_ab_edged[0], 1728.0, rtol=1e-3, atol=1.0), k_cross_ab_edged


if __name__ == "__main__":
    test_tiny_example()
    print("tiny example OK: K_AB(1.5)=1728, K_AC(1.5)=0, K_A=K_D=1152")
