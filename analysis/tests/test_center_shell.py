"""Center-and-shell geometry and both-direction cross-K."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainstem_patterns.direction import shell_scale_windows  # noqa: E402
from brainstem_patterns.estimators import ball_volume, cross_k  # noqa: E402
from brainstem_patterns.toys import CENTER_SHELL_DESIGN, make_toy_suite, shell_geometry_report  # noqa: E402
from brainstem_patterns.windows import t_grid  # noqa: E402


def _suite_by_name() -> dict:
    suite = make_toy_suite(n_points=80, seed=42)
    return {toy_pair.name: toy_pair for toy_pair in suite}


def test_center_shell_geometry() -> None:
    toy_pair = _suite_by_name()["center_and_shell"]
    report = shell_geometry_report(
        toy_pair.coords_a, toy_pair.coords_b, toy_pair.window
    )
    assert report["n_a"] == 80
    assert report["n_b"] == 80
    assert report["n_b_inside_core_radius"] == 0
    assert report["n_b_inside_design_inner"] == 0
    assert report["n_b_inside_clearance"] == 0
    assert report["gap_shell_minus_core"] > 0
    assert report["min_distance_b_to_a"] >= CENTER_SHELL_DESIGN["min_clearance"] - 1e-9
    assert report["shell_inner_min"] >= CENTER_SHELL_DESIGN["shell_inner"] - 1e-9


def test_partial_overlap_is_present() -> None:
    toy_pair = _suite_by_name()["partial_overlap"]
    assert len(toy_pair.coords_a) == 80
    assert len(toy_pair.coords_b) == 80
    minimum_ab_distance = cdist(toy_pair.coords_a, toy_pair.coords_b).min()
    assert minimum_ab_distance < 0.5


def test_center_shell_hole_then_ring() -> None:
    toy_pair = _suite_by_name()["center_and_shell"]
    distances = t_grid(toy_pair.window, n_distances=25, fraction=0.25)
    independence_volume = ball_volume(distances)
    k_ab = cross_k(
        toy_pair.coords_a, toy_pair.coords_b, distances, toy_pair.window, edge=False
    )
    k_ba = cross_k(
        toy_pair.coords_b, toy_pair.coords_a, distances, toy_pair.window, edge=False
    )
    report = shell_geometry_report(
        toy_pair.coords_a, toy_pair.coords_b, toy_pair.window
    )
    distances_inside_hole = distances < report["min_distance_b_to_a"]
    distances_on_shell_ring = (distances >= report["shell_inner_min"]) & (
        distances <= report["shell_outer_max"]
    )
    assert distances_inside_hole.any()
    assert distances_on_shell_ring.any()
    assert np.all(k_ab[distances_inside_hole] == 0)
    assert np.all(k_ba[distances_inside_hole] == 0)
    assert np.all(k_ab[distances_inside_hole] - independence_volume[distances_inside_hole] < 0)
    assert np.all(k_ba[distances_inside_hole] - independence_volume[distances_inside_hole] < 0)
    assert np.all(k_ab[distances_on_shell_ring] - independence_volume[distances_on_shell_ring] > 0)
    assert np.all(k_ba[distances_on_shell_ring] - independence_volume[distances_on_shell_ring] > 0)

    scale_windows = shell_scale_windows(distances, report)
    assert scale_windows["hole"].any()
    assert scale_windows["clearance_gap"].any()
    assert scale_windows["shell_wall"].any()
    assert scale_windows["box_edge"].any()
    assert np.max(distances[scale_windows["hole"]]) < report["min_distance_b_to_a"]
    assert np.min(distances[scale_windows["clearance_gap"]]) >= report["min_distance_b_to_a"]
    assert np.max(distances[scale_windows["clearance_gap"]]) < report["shell_inner_min"]
    assert np.min(distances[scale_windows["shell_wall"]]) >= CENTER_SHELL_DESIGN["shell_inner"]
    assert np.max(distances[scale_windows["shell_wall"]]) <= 2.1 + 1e-9
    assert np.min(distances[scale_windows["box_edge"]]) > 2.1


if __name__ == "__main__":
    test_center_shell_geometry()
    test_partial_overlap_is_present()
    test_center_shell_hole_then_ring()
    print("center-shell tests OK")
