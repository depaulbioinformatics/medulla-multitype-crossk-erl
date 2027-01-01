"""Recompute adjacent-radius cross-K terms for BH-selected neuronal pairs.

Uses soma coordinates, the 10,440-pair inference table, and the computed
curves. Each pair retains the edge-sampling count and random seed used in
its shift test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ANALYSIS = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS.parent
sys.path.insert(0, str(ANALYSIS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

import config  # noqa: E402
from brainstem_patterns.cluster_pairs import sample_window  # noqa: E402
from brainstem_patterns.estimators import ball_volume, precompute_focal_edge_weights  # noqa: E402
from brainstem_patterns.io_merfish import extract_cluster, load_clusters  # noqa: E402

INFERENCE = ROOT / "results/neuronal/inference"
DEFAULT_OUTPUT = ROOT / "results/neuronal/curve_components"


def run(output: Path = DEFAULT_OUTPUT, pair: tuple[int, int] | None = None) -> dict:
    neurons = load_clusters(config.CLUSTER_CSV)
    window = sample_window(neurons)
    table = pd.read_csv(INFERENCE / "pairwise/all_pairs_inference_v2_M999.csv")
    selected = table.loc[table.bh_reject_v2.astype(bool)].copy()
    if len(selected) != 242:
        raise AssertionError(f"Expected 242 BH selections, found {len(selected)}")
    if pair is not None:
        selected = selected.loc[selected.cluster_A.eq(pair[0]) & selected.cluster_B.eq(pair[1])]
        if len(selected) != 1:
            raise ValueError(f"Pair {pair} is not a BH selection")

    rows = []
    largest_curve_error = 0.0
    with np.load(INFERENCE / "arrays/all_pairs_curves_envelopes_v2_M999.npz") as saved:
        radii = np.asarray(saved["radii"], float)
        lookup = {(int(a), int(b)): i for i, (a, b) in
                  enumerate(zip(saved["cluster_A"], saved["cluster_B"]))}
        for record in selected.itertuples(index=False):
            a_id, b_id = int(record.cluster_A), int(record.cluster_B)
            a, b = extract_cluster(neurons, a_id), extract_cluster(neurons, b_id)
            if len(a) != int(record.n_A) or len(b) != int(record.n_B):
                raise AssertionError(f"Neuron count mismatch for {a_id}, {b_id}")
            distances = cdist(a, b)
            counts = np.stack([(distances <= r).sum(axis=1) for r in radii]).astype(float)
            edge_fraction = precompute_focal_edge_weights(
                a, radii, window, n_mc=int(record.edge_sample_count),
                seed=int(record.random_seed))
            weights = 1.0 / edge_fraction
            factor = window.volume / (len(a) * len(b))
            centered = factor * (counts * weights).sum(axis=1) - ball_volume(radii)
            saved_centered = np.asarray(saved["centered"][lookup[a_id, b_id]], float)
            curve_error = float(np.max(np.abs(centered - saved_centered)))
            largest_curve_error = max(largest_curve_error, curve_error)
            if curve_error >= 1e-10:
                raise AssertionError(f"Saved curve mismatch for {a_id}, {b_id}: {curve_error}")

            delta_count = factor * np.sum(
                (weights[1:] + weights[:-1]) / 2 * np.diff(counts, axis=0), axis=1)
            delta_edge = factor * np.sum(
                (counts[1:] + counts[:-1]) / 2 * np.diff(weights, axis=0), axis=1)
            delta_reference = -np.diff(ball_volume(radii))
            delta_centered = np.diff(centered)
            residual = delta_centered - delta_count - delta_edge - delta_reference
            dr = np.diff(radii)
            for i in range(len(dr)):
                rows.append(dict(
                    cluster_A=a_id, cluster_B=b_id,
                    left_mm=float(radii[i]), right_mm=float(radii[i + 1]),
                    delta_count=float(delta_count[i]), delta_edge=float(delta_edge[i]),
                    delta_reference=float(delta_reference[i]),
                    delta_centered=float(delta_centered[i]),
                    count_slope=float(delta_count[i] / dr[i]),
                    edge_slope=float(delta_edge[i] / dr[i]),
                    reference_slope=float(delta_reference[i] / dr[i]),
                    centered_slope=float(delta_centered[i] / dr[i]),
                    identity_residual=float(residual[i])))

    result = pd.DataFrame(rows)
    if len(result) != len(selected) * 19:
        raise AssertionError("Expected 19 adjacent intervals per pair")
    if result.delta_count.min() < -1e-10 or result.delta_edge.min() < -1e-10:
        raise AssertionError("Count or edge component became negative")
    if result.delta_reference.max() >= 0 or result.identity_residual.abs().max() >= 1e-10:
        raise AssertionError("Ball-volume sign or increment identity failed")
    output.mkdir(parents=True, exist_ok=True)
    stem = "bh_selected_increments" if pair is None else f"pair_{pair[0]}_{pair[1]}_increments"
    result.to_csv(output / f"{stem}.csv", index=False)
    result_path = output / f"{stem}.csv"
    try:
        reported_path = str(result_path.resolve().relative_to(ROOT))
    except ValueError:
        reported_path = str(result_path)
    summary = dict(pairs=len(selected), intervals=len(result),
                   falling_centered_intervals=int((result.delta_centered < 0).sum()),
                   largest_saved_curve_error=largest_curve_error,
                   largest_identity_residual=float(result.identity_residual.abs().max()),
                   output=reported_path)
    (output / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pair", nargs=2, type=int, metavar=("A", "B"))
    args = parser.parse_args()
    print(json.dumps(run(args.output, tuple(args.pair) if args.pair else None), indent=2))
