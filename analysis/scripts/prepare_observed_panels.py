"""Prepare soma-coordinate and directional-coverage panels for two observed pairs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures/panels"
NEURONS = ROOT / "data/medullary_neurons_with_cluster_labels.csv"
CURVES = ROOT / "results/neuronal/inference/arrays/all_pairs_curves_envelopes_v2_M999.npz"
PAIRS = ((3, 15), (3, 51))


def main() -> None:
    neurons = pd.read_csv(NEURONS)
    points = []
    coverage = []
    with np.load(CURVES) as curves:
        radii = curves["radii"]
        for a, b in PAIRS:
            pair_points = []
            for cluster, population in ((a, "A"), (b, "B")):
                xyz = neurons.loc[neurons["cluster_id_k=145"].eq(cluster),
                                  ["x_ccf", "y_ccf", "z_ccf"]].to_numpy(float)
                pair_points.append(xyz)
                for index, (x, y, z) in enumerate(xyz):
                    points.append(dict(cluster_A=a, cluster_B=b, population=population,
                                       cluster=cluster, point_index=index,
                                       x_mm=x, y_mm=y, z_mm=z))
            aa, bb = pair_points
            hit = np.flatnonzero((curves["cluster_A"] == a) & (curves["cluster_B"] == b))
            if len(hit) != 1:
                raise ValueError(f"Saved curve for {a}-{b} is missing or duplicated")
            distances = cdist(aa, bb)
            centered = curves["centered"][hit[0]]
            for index, radius in enumerate(radii):
                coverage.append(dict(cluster_A=a, cluster_B=b, radius_index=index,
                                     radius_mm=radius, centered_crossk=centered[index],
                                     proximity_A_to_B=np.mean(distances.min(axis=1) <= radius),
                                     proximity_B_to_A=np.mean(distances.min(axis=0) <= radius)))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(points).to_csv(OUT / "observed_soma_coordinates.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "directional_coverage.csv", index=False)
    print(f"Prepared {len(points)} soma rows and {len(coverage)} curve rows in {OUT}")


if __name__ == "__main__":
    main()
