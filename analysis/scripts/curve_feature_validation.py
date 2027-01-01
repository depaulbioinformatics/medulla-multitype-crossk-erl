"""Check adjacent-radius cross-K changes in controlled patterns.

For consecutive radii r0 < r1, decompose the centered curve increment into
new cross-pair counts, changed focal edge fractions, and the homogeneous
ball-volume reference term. This is an exact finite-sample identity. It does
not assign a unique spatial cause or a pointwise significance claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ANALYSIS = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ANALYSIS.parent / "results/controlled/single_realization/full_all_12_seed_42"
OUTPUT = ANALYSIS.parent / "results/verification/curve_components/full_all_12_seed_42"
os.environ["MPLCONFIGDIR"] = str(OUTPUT / ".matplotlib_cache")
sys.path.insert(0, str(ANALYSIS))

import numpy as np  # noqa: E402
from brainstem_patterns.estimators import ball_volume, precompute_focal_edge_weights  # noqa: E402
from brainstem_patterns.windows import Cuboid  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_crossings(values: np.ndarray) -> int:
    """Strict changes of sign between sampled radii; exact zeros are separate."""
    return int(np.sum(values[:-1] * values[1:] < 0))


def run(source_dir: Path = DEFAULT_SOURCE, output: Path = OUTPUT) -> dict:
    source_dir = source_dir.resolve(); output = output.resolve()
    allowed = (ANALYSIS.parent / "results").resolve()
    if source_dir != allowed and allowed not in source_dir.parents:
        raise ValueError("Controlled input must be in the repository results tree")
    if output != allowed and allowed not in output.parents:
        raise ValueError("Output must be in the repository results tree")
    output.mkdir(parents=True, exist_ok=True)
    with (source_dir / "case_manifest.csv").open() as handle:
        cases = list(csv.DictReader(handle))
    components, summaries = [], []
    for case in cases:
        source = Path(case["saved_arrays"])
        if not source.is_absolute():
            source = ANALYSIS.parent / source
        expected_hash = case["saved_arrays_sha256"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Saved arrays changed for {case['configuration']}")
        with np.load(source) as saved:
            a, b = saved["coords_a"].copy(), saved["coords_b"].copy()
            radii, observed = saved["radii"].copy(), saved["observed"].copy()
            shift_sims = saved["shift_simulations"].copy()
            lower, upper = saved["window_lower"].copy(), saved["window_upper"].copy()
        window = Cuboid(lower, upper)
        edge = precompute_focal_edge_weights(a, radii, window,
                                             n_mc=int(case["edge_samples"]),
                                             seed=int(case["shift_seed"]))
        distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        counts = (distances[None, :, :] <= radii[:, None, None]).sum(axis=2)
        factor = window.volume / (len(a) * len(b))
        reconstructed = factor * np.sum(counts / edge, axis=1)
        observed_error = float(np.max(np.abs(reconstructed-observed)))
        centered = observed - ball_volume(radii)
        shift_mean_departure = observed - shift_sims.mean(axis=0)
        largest_rise_index = int(np.argmax(np.diff(centered)))
        residuals = []
        for k in range(1, len(radii)):
            new_pair_term = factor * float(np.sum((counts[k]-counts[k-1]) / edge[k]))
            edge_change_term = factor * float(np.sum(
                counts[k-1] * (1.0/edge[k] - 1.0/edge[k-1])))
            benchmark_term = -float(ball_volume(radii[k])-ball_volume(radii[k-1]))
            observed_change = float(centered[k]-centered[k-1])
            residual = observed_change-(new_pair_term+edge_change_term+benchmark_term)
            residuals.append(abs(residual))
            components.append(dict(configuration=case["configuration"],
                                   radius_left=float(radii[k-1]),
                                   radius_right=float(radii[k]),
                                   new_cross_pairs=int(np.sum(counts[k]-counts[k-1])),
                                   new_pair_term=new_pair_term,
                                   edge_change_term=edge_change_term,
                                   homogeneous_reference_term=benchmark_term,
                                   observed_centered_change=observed_change,
                                   algebraic_residual=float(residual),
                                   curve_status="descriptive identity check; no pointwise inference"))
        summaries.append(dict(configuration=case["configuration"],
                              n_A=len(a), n_B=len(b),
                              max_observed_reconstruction_error=observed_error,
                              max_increment_identity_error=max(residuals),
                              centered_strict_zero_crossings=count_crossings(centered),
                              shift_mean_strict_zero_crossings=count_crossings(shift_mean_departure),
                              radii_with_different_centered_and_shift_mean_signs=int(np.sum(
                                  np.sign(centered) != np.sign(shift_mean_departure))),
                              largest_centered_rise_left_radius=float(radii[largest_rise_index]),
                              largest_centered_rise_right_radius=float(radii[largest_rise_index+1]),
                              interpretation="Exact accounting; geometry and null significance require separate evaluation"))
    write_csv(output / "increment_components.csv", components)
    write_csv(output / "curve_feature_summary.csv", summaries)
    maximum = max(max(row["max_observed_reconstruction_error"],
                  row["max_increment_identity_error"]) for row in summaries)
    result = dict(source_controlled_run=str(source_dir.relative_to(ANALYSIS.parent)), cases=len(cases),
                  adjacent_radius_intervals=len(components),
                  maximum_algebraic_error=maximum,
                  identity_passed=bool(maximum < 1e-9),
                  status="Exact curve accounting; geometric interpretation remains under review")
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["identity_passed"]:
        raise AssertionError(f"Curve increment identity exceeded tolerance: {maximum}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2))
