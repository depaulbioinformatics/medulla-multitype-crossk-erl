"""Verify cross-K and ERL formulas against estimator code and result tables.

The check recalculates statistics from recorded coordinates and curve ensembles.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import binomtest, false_discovery_control

ANALYSIS = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ANALYSIS.parent / "results/figures/data/.matplotlib_cache"))
sys.path.insert(0, str(ANALYSIS))
from brainstem_patterns.erl import extreme_rank_length_envelope  # noqa: E402
from brainstem_patterns.estimators import ball_volume, cross_k, precompute_focal_edge_weights  # noqa: E402
from brainstem_patterns.windows import Cuboid  # noqa: E402

CONTROLLED = ANALYSIS.parent / "results/controlled/single_realization/full_all_12_seed_42"
REPEATED = ANALYSIS.parent / "results/controlled/repeated_realizations/three_generators_200"
FIG_DATA = ANALYSIS.parent / "results/figures/data"
SCREEN = (ANALYSIS.parent / "results/neuronal/inference/pairwise/"
          "all_pairs_inference_v2_M999.csv")
OUT = ANALYSIS.parent / "results/audits/manuscript_equation_audit.json"


def maximum_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def controlled_checks() -> dict:
    manifest = pd.read_csv(CONTROLLED / "case_manifest.csv")
    decisions = pd.read_csv(CONTROLLED / "experiment_results.csv")
    assert len(manifest) == 12 and len(decisions) == 24
    observed_errors, literal_errors, decomposition_errors = [], [], []
    p_errors, centered_p_errors, model_observed_differences = [], [], {}
    minimum_edge_fraction = 1.0
    largest_edge_fraction_increase = 0.0
    minimum_count_component = float("inf")
    minimum_edge_component = float("inf")
    for case in manifest.itertuples(index=False):
        with np.load(CONTROLLED / f"{case.configuration}_curves.npz") as saved:
            radii = saved["radii"].copy()
            a, b = saved["coords_a"].copy(), saved["coords_b"].copy()
            lower, upper = saved["window_lower"].copy(), saved["window_upper"].copy()
            curves = {
                "toroidal_shift": (saved["observed"].copy(), saved["shift_simulations"].copy(),
                                   int(case.shift_seed)),
                "random_label": (saved["label_observed"].copy(), saved["label_simulations"].copy(),
                                  int(case.label_seed)),
            }
        assert a.shape == b.shape == (80, 3) and len(radii) == 20
        assert np.allclose(radii, np.linspace(.125, 2.5, 20))
        window = Cuboid(lower, upper)
        distances = cdist(a, b)
        counts = np.stack([(distances <= radius).sum(axis=1) for radius in radii])
        model_observed_differences[case.configuration] = maximum_error(
            curves["toroidal_shift"][0], curves["random_label"][0])
        for model, (observed, simulations, edge_seed) in curves.items():
            assert simulations.shape == (999, 20)
            direct = cross_k(a, b, radii, window, edge=True, n_mc=500, seed=edge_seed)
            observed_errors.append(maximum_error(observed, direct))
            fractions = precompute_focal_edge_weights(
                a, radii, window, n_mc=500, seed=edge_seed)
            minimum_edge_fraction = min(minimum_edge_fraction, float(fractions.min()))
            largest_edge_fraction_increase = max(
                largest_edge_fraction_increase, float(np.diff(fractions, axis=0).max()))
            literal = window.volume / (len(a) * len(b)) * (counts / fractions).sum(axis=1)
            literal_errors.append(maximum_error(observed, literal))
            ranked = extreme_rank_length_envelope(observed, simulations)
            centered = extreme_rank_length_envelope(
                observed - ball_volume(radii),
                simulations - ball_volume(radii)[None, :])
            recorded = decisions.loc[
                decisions.configuration.eq(case.configuration) &
                decisions.reference_model.eq(model)]
            assert len(recorded) == 1
            p_errors.append(abs(float(recorded.iloc[0].conservative_erl_p)
                                - ranked["p_interval_upper"]))
            centered_p_errors.append(abs(ranked["p_interval_upper"]
                                         - centered["p_interval_upper"]))
            if model == "toroidal_shift":
                weights = 1 / fractions
                scale = window.volume / (len(a) * len(b))
                d_count = scale * np.sum(
                    (weights[1:] + weights[:-1]) / 2 * np.diff(counts, axis=0), axis=1)
                d_edge = scale * np.sum(
                    (counts[1:] + counts[:-1]) / 2 * np.diff(weights, axis=0), axis=1)
                d_volume = -np.diff(ball_volume(radii))
                minimum_count_component = min(minimum_count_component, float(d_count.min()))
                minimum_edge_component = min(minimum_edge_component, float(d_edge.min()))
                decomposition_errors.append(maximum_error(
                    np.diff(observed - ball_volume(radii)),
                    d_count + d_edge + d_volume))
    assert max(observed_errors) < 1e-11
    assert max(literal_errors) < 1e-11
    assert max(decomposition_errors) < 1e-10
    assert max(p_errors) < 1e-12
    assert max(centered_p_errors) < 1e-12
    assert minimum_edge_fraction > 0
    assert largest_edge_fraction_increase <= 0
    assert minimum_count_component >= 0 and minimum_edge_component >= 0
    return {
        "cases": 12, "reference_ensembles": 24, "adjacent_radius_changes": 228,
        "max_observed_reconstruction_error": max(observed_errors),
        "max_literal_estimator_error": max(literal_errors),
        "max_decomposition_residual": max(decomposition_errors),
        "max_conservative_erl_p_error": max(p_errors),
        "max_centering_p_error": max(centered_p_errors),
        "minimum_estimated_edge_fraction": minimum_edge_fraction,
        "largest_edge_fraction_increase": largest_edge_fraction_increase,
        "minimum_count_component": minimum_count_component,
        "minimum_edge_component": minimum_edge_component,
        "different_observed_curves_due_to_edge_seed": {
            key: value for key, value in model_observed_differences.items() if value > 1e-12},
    }


def tissue_decomposition_signs() -> dict:
    path = (ANALYSIS.parent / "results/neuronal/curve_components/"
            "bh_selected_increments.csv")
    rows = pd.read_csv(path)
    assert len(rows) == 242 * 19
    assert rows.delta_count.min() >= 0 and rows.delta_edge.min() >= 0
    assert rows.delta_reference.max() < 0
    residual = maximum_error(
        rows.delta_centered,
        rows.delta_count + rows.delta_edge + rows.delta_reference)
    assert residual < 1e-10
    return {"checked_intervals": len(rows),
            "negative_count_components": int((rows.delta_count < 0).sum()),
            "negative_edge_components": int((rows.delta_edge < 0).sum()),
            "nonnegative_ball_volume_components": int((rows.delta_reference >= 0).sum()),
            "falling_centered_intervals": int((rows.delta_centered < 0).sum()),
            "max_decomposition_residual": residual}


def coverage_checks() -> dict:
    points = pd.read_csv(FIG_DATA / "observed_soma_coordinates_panel_data.csv")
    saved = pd.read_csv(FIG_DATA / "directional_coverage_panel_data.csv")
    errors = []
    for target in (15, 51):
        subset = points.loc[points.cluster_A.eq(3) & points.cluster_B.eq(target)]
        a = subset.loc[subset.population.eq("A"), ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        b = subset.loc[subset.population.eq("B"), ["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        rows = saved.loc[saved.cluster_A.eq(3) & saved.cluster_B.eq(target)].sort_values(
            "radius_mm")
        assert len(rows) == 20
        distances = cdist(a, b)
        for row in rows.itertuples(index=False):
            errors.append(abs(float(np.mean(distances.min(axis=1) <= row.radius_mm))
                              - row.proximity_A_to_B))
            errors.append(abs(float(np.mean(distances.min(axis=0) <= row.radius_mm))
                              - row.proximity_B_to_A))
    assert max(errors) < 1e-12
    return {"pairs": ["3→15", "3→51"], "max_directional_coverage_error": max(errors)}


def multiplicity_checks() -> dict:
    rows = pd.read_csv(SCREEN)
    assert len(rows) == 10440
    p = rows.conservative_erl_p_v2.to_numpy(float)
    assert np.array_equal(p, rows.erl_p_upper.to_numpy(float))
    bh = false_discovery_control(p, method="bh")
    by = false_discovery_control(p, method="by")
    assert maximum_error(bh, rows.bh_adjusted_v2) < 1e-12
    assert maximum_error(by, rows.by_adjusted_v2) < 1e-12
    assert np.array_equal(bh <= .05, rows.bh_reject_v2)
    assert np.array_equal(by <= .05, rows.by_reject_v2)
    harmonic = sum(1 / j for j in range(1, len(rows) + 1))
    floor_bh = int(np.ceil(len(rows) / (.05 * 1000)))
    floor_by = int(np.ceil(len(rows) * harmonic / (.05 * 1000)))
    assert (floor_bh, floor_by) == (209, 2053)
    assert (int((p <= .05).sum()), int((bh <= .05).sum()), int((by <= .05).sum())) == (
        1836, 242, 0)
    midpoint_reject = rows.historical_erl_score.to_numpy(float) <= .05
    conservative_reject = p <= .05
    changed = rows.loc[midpoint_reject != conservative_reject, ["cluster_A", "cluster_B"]]
    assert int(midpoint_reject.sum()) == 1837
    assert changed.to_numpy(int).tolist() == [[94, 132]]
    return {"tested_pairs": len(rows), "nominal_rejections": int((p <= .05).sum()),
            "bh_selections": int((bh <= .05).sum()),
            "by_selections": int((by <= .05).sum()),
            "historical_midpoint_score_rejections": int(midpoint_reject.sum()),
            "changed_to_conservative_nonrejection": changed.to_numpy(int).tolist(),
            "bh_floor_block_requirement": floor_bh,
            "by_floor_block_requirement": floor_by}


def wilson_checks() -> dict:
    rows = pd.read_csv(REPEATED / "realization_results.csv")
    summary = pd.read_csv(REPEATED / "summary_table.csv")
    assert len(rows) == 600 and len(summary) == 9
    outcomes = {"toroidal_shift": "shift_reject_005",
                "random_label": "label_reject_005",
                "decision_disagreement": "decision_disagreement"}
    errors = []
    for row in summary.itertuples(index=False):
        subset = rows.loc[rows.configuration.eq(row.configuration)]
        count = int(subset[outcomes[row.outcome]].sum())
        interval = binomtest(count, len(subset)).proportion_ci(
            confidence_level=.95, method="wilson")
        assert count == row.count and len(subset) == row.independent_realizations == 200
        errors.extend([abs(interval.low - row.wilson_95_lower),
                       abs(interval.high - row.wilson_95_upper)])
    assert max(errors) < 1e-12
    return {"realization_rows": len(rows), "wilson_intervals": len(summary),
            "max_interval_endpoint_error": max(errors)}


def main() -> None:
    result = {"status": "PASS", "estimator_erl_decomposition": controlled_checks(),
              "tissue_decomposition_signs": tissue_decomposition_signs(),
              "directional_coverage": coverage_checks(),
              "multiplicity": multiplicity_checks(),
              "wilson_intervals": wilson_checks(),
              "scope": "Implementation and saved-output checks; does not prove the tissue null or the population cross-K model"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
