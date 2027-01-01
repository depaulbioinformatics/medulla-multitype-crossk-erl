#!/usr/bin/env python3
"""Estimate shift-test rejection frequencies for uniform point patterns."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data/medullary_neurons_with_cluster_labels.csv"
OUT = ROOT.parent / "results/calibration/uniform_construction"
COORDS = ["x_ccf", "y_ccf", "z_ccf"]

import sys
sys.path.insert(0, str(ROOT))
from brainstem_patterns.estimators import cross_k, precompute_focal_edge_weights
from brainstem_patterns.windows import Cuboid
from brainstem_patterns.reference_checks import reference_erl


def exact_interval(success: int, total: int) -> tuple[float, float]:
    if success == 0:
        return 0.0, float(beta.ppf(0.975, 1, total))
    if success == total:
        return float(beta.ppf(0.025, total, 1)), 1.0
    return float(beta.ppf(0.025, success, total - success + 1)), float(beta.ppf(0.975, success + 1, total - success))


def uniform_pair(rng: np.random.Generator, n_a: int, n_b: int, window: Cuboid) -> tuple[np.ndarray, np.ndarray]:
    return (rng.uniform(window.lower_corner, window.upper_corner, size=(n_a, 3)),
            rng.uniform(window.lower_corner, window.upper_corner, size=(n_b, 3)))


def run_uniform_calibration(radii: np.ndarray, window: Cuboid) -> pd.DataFrame:
    rows = []
    design = [(2, 80), (5, 80), (20, 80), (80, 80)]
    replicates = 200
    for n_a, n_b in design:
        for rep in range(replicates):
            data_rng = np.random.default_rng(1000000 + 10000 * n_a + rep)
            sim_rng = np.random.default_rng(2000000 + 10000 * n_a + rep)
            a, b = uniform_pair(data_rng, n_a, n_b, window)
            weights = precompute_focal_edge_weights(a, radii, window, n_mc=200, seed=3000000 + n_a + rep)
            observed = cross_k(a, b, radii, window, focal_edge_weights=weights, n_mc=200, seed=3000000 + n_a + rep)
            sims = []
            for _ in range(199):
                shift = sim_rng.uniform(0.0, window.side_lengths)
                sims.append(cross_k(a, window.wrap(b + shift), radii, window, focal_edge_weights=weights, n_mc=200, seed=4000000 + n_a + rep))
            erl = reference_erl(np.vstack([observed, np.asarray(sims)]))
            rows.append({"case": "uniform_null", "n_A": n_a, "n_B": n_b, "replicate": rep,
                         "shifts": 199, "edge_samples": 200, "conservative_p": float(erl["upper"][0]),
                         "reject_p_le_0_05": bool(erl["upper"][0] <= 0.05)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    coords = df[COORDS].to_numpy(float)
    window = Cuboid.from_points(coords)
    radii = np.linspace(window.shortest_side * 0.25 / 20, window.shortest_side * 0.25, 20)
    calibration = run_uniform_calibration(radii, window)
    calibration.to_csv(OUT / "uniform_calibration_replicates.csv", index=False)
    summary_rows = []
    for (n_a, n_b), group in calibration.groupby(["n_A", "n_B"]):
        k = int(group["reject_p_le_0_05"].sum()); lo, hi = exact_interval(k, len(group))
        summary_rows.append({"n_A": int(n_a), "n_B": int(n_b), "replicates": len(group), "rejections": k,
                             "rejection_rate": k / len(group), "binomial_95_lower": lo, "binomial_95_upper": hi})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "uniform_calibration_summary.csv", index=False)
    status = {"status": "UNIFORM_CALIBRATION_COMPLETE",
              "uniform_null_replicates": len(calibration),
              "window": {"lower": window.lower_corner.tolist(), "upper": window.upper_corner.tolist(), "volume": window.volume},
              "radii": radii.tolist()}
    (OUT / "verification_stage_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
