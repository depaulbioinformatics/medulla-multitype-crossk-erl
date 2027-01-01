"""Read the k=145 neuron table and extract CCF soma coordinates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLUSTER_COL = "cluster_id_k=145"  # DABCON neuron clustering
COORD_COLS = ("x_ccf", "y_ccf", "z_ccf")  # Allen CCF, millimetres


def load_clusters(path: Path) -> pd.DataFrame:
    """Neuron table: one row per cell, k=145 label + CCF xyz."""
    cluster_table = pd.read_csv(path)
    required = ["cell_label", *COORD_COLS, CLUSTER_COL]
    missing = [column for column in required if column not in cluster_table.columns]
    if missing:
        raise ValueError(f"Cluster CSV missing columns: {missing}")
    cluster_table[CLUSTER_COL] = cluster_table[CLUSTER_COL].astype(int)
    return cluster_table


def cluster_sizes(cluster_table: pd.DataFrame) -> pd.Series:
    """Number of cells per cluster_id_k=145."""
    return cluster_table[CLUSTER_COL].value_counts().sort_index()


def extract_cluster(cluster_table: pd.DataFrame, cluster_id: int) -> np.ndarray:
    """(n, 3) CCF coordinates for one k=145 cluster."""
    cluster_rows = cluster_table.loc[
        cluster_table[CLUSTER_COL] == int(cluster_id), list(COORD_COLS)
    ]
    return cluster_rows.to_numpy(dtype=float)
