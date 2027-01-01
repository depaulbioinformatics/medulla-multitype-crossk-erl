"""
cluster_pairs.py — unordered cluster pairs, centred Cross-K, and ERL.

Enumerates the 145 neuronal clusters, scores each pair on the shared
sample-box cuboid, and records the mean centred curve, its sign, and
the random-shift ERL result. Cross-K, wrapping, and ERL themselves
remain in estimators.py, windows.py, nulls.py, and erl.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .erl import run_erl_experiment
from .estimators import ball_volume
from .io_merfish import CLUSTER_COL, COORD_COLS
from .windows import Cuboid

NEAR_ZERO_TOLERANCE = 1e-8
WINDOW_ID = "sample_box_all_neurons"
DISTANCE_GRID_ID = "t_grid_n20_frac0.25"


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def manifest_matches(path: Path, manifest: dict) -> bool:
    if not path.exists():
        return False
    return json.loads(path.read_text()) == manifest


def unique_cluster_ids(cluster_table: pd.DataFrame) -> np.ndarray:
    return np.sort(cluster_table[CLUSTER_COL].unique().astype(int))


def unordered_pairs(cluster_ids: np.ndarray) -> list[tuple[int, int]]:
    """All C(n, 2) unordered cluster pairs with A < B."""
    return [(int(a), int(b)) for a, b in combinations(cluster_ids, 2)]


def pair_seed(master_seed: int, cluster_a: int, cluster_b: int) -> int:
    """Deterministic seed for one pair. Independent of the order pairs are scored."""
    payload = f"{int(master_seed)}:{int(cluster_a)}:{int(cluster_b)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def classify_centered_sign(mean_value: float, tolerance: float = NEAR_ZERO_TOLERANCE) -> str:
    """Sign of mean ΔK relative to the Poisson ball (4/3)πt³."""
    if not np.isfinite(mean_value):
        return "undefined"
    if abs(mean_value) <= tolerance:
        return "near_zero"
    return "positive" if mean_value > 0.0 else "negative"


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg q-values for the raw ERL p-values.

    Pairs that share a cluster are dependent, so the q-values are a
    multiple-testing summary rather than an independent-test guarantee.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    q = np.full(n, np.nan)
    finite = np.isfinite(p)
    if not np.any(finite):
        return q
    order = np.argsort(p[finite])
    ranked = p[finite][order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    q_finite = np.empty(m)
    q_finite[order] = adjusted
    q[finite] = q_finite
    return q


def sample_window(cluster_table: pd.DataFrame) -> Cuboid:
    """Axis-aligned bounding box of every retained neuron."""
    coordinates = cluster_table[list(COORD_COLS)].to_numpy(dtype=float)
    return Cuboid.from_points(coordinates)


def cluster_geometry_row(cluster_id: int, coordinates: np.ndarray) -> dict:
    """Centroid, extent, principal-axis fractions, and nearest-neighbour distances."""
    n = len(coordinates)
    row = {
        "cluster_id": int(cluster_id),
        "n": int(n),
        "centroid_x": np.nan,
        "centroid_y": np.nan,
        "centroid_z": np.nan,
        "span_x": np.nan,
        "span_y": np.nan,
        "span_z": np.nan,
        "rms_radius": np.nan,
        "anisotropy": np.nan,
        "nearest_neighbour_median": np.nan,
        "nearest_neighbour_mean": np.nan,
        "pc1_fraction": np.nan,
        "pc2_fraction": np.nan,
        "pc3_fraction": np.nan,
        "geometry_class": "too_small",
        "warning_flags": "",
    }
    if n == 0:
        row["warning_flags"] = "empty"
        return row
    centroid = coordinates.mean(axis=0)
    span = coordinates.max(axis=0) - coordinates.min(axis=0)
    centered = coordinates - centroid
    rms = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    row.update(
        {
            "centroid_x": float(centroid[0]),
            "centroid_y": float(centroid[1]),
            "centroid_z": float(centroid[2]),
            "span_x": float(span[0]),
            "span_y": float(span[1]),
            "span_z": float(span[2]),
            "rms_radius": rms,
        }
    )
    warnings = []
    if n < 4:
        warnings.append("n_lt_4")
    if n < 30:
        warnings.append("n_lt_30")
    if n >= 2:
        distances = cdist(coordinates, coordinates)
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1)
        row["nearest_neighbour_median"] = float(np.median(nearest))
        row["nearest_neighbour_mean"] = float(np.mean(nearest))
    if n >= 3:
        covariance = np.cov(centered, rowvar=False)
        values, _ = np.linalg.eigh(covariance)
        values = np.clip(values[::-1], 0.0, None)
        total = float(values.sum())
        if total > 0:
            fractions = values / total
            row["pc1_fraction"] = float(fractions[0])
            row["pc2_fraction"] = float(fractions[1]) if len(fractions) > 1 else np.nan
            row["pc3_fraction"] = float(fractions[2]) if len(fractions) > 2 else np.nan
            row["anisotropy"] = float(1.0 - values[-1] / values[0]) if values[0] > 0 else 0.0
        row["geometry_class"] = classify_geometry(row, n)
    row["warning_flags"] = ";".join(warnings) or "none"
    return row


def classify_geometry(row: dict, n: int) -> str:
    """Coarse spatial class from anisotropy, RMS radius, and nearest-neighbour spacing."""
    if n < 8:
        return "too_small"
    anisotropy = row.get("anisotropy")
    pc1 = row.get("pc1_fraction")
    rms = row.get("rms_radius")
    nn = row.get("nearest_neighbour_median")
    if not np.isfinite(anisotropy) or not np.isfinite(pc1):
        return "irregular"
    if pc1 >= 0.75 and anisotropy >= 0.70:
        return "elongated"
    if np.isfinite(rms) and np.isfinite(nn) and nn > 0 and rms / nn >= 8.0:
        return "diffuse"
    if np.isfinite(rms) and rms <= 0.45 and anisotropy < 0.55:
        return "compact"
    return "irregular"


def run_one_pair(
    coordinates_a: np.ndarray,
    coordinates_b: np.ndarray,
    window: Cuboid,
    distances: np.ndarray,
    *,
    cluster_a: int,
    cluster_b: int,
    n_shifts: int,
    seed: int,
    edge_sample_count: int,
    alpha: float,
) -> dict:
    """Observed centred Cross-K and random-shift ERL for one unordered pair."""
    started = time.perf_counter()
    warnings = []
    if len(coordinates_a) < 4 or len(coordinates_b) < 4:
        warnings.append("small_n")
    result = run_erl_experiment(
        coordinates_a,
        coordinates_b,
        distances,
        window,
        null_model="random_shift",
        n_simulations=n_shifts,
        seed=seed,
        edge_sample_count=edge_sample_count,
        alpha=alpha,
    )
    if result["null_model"] != "random_shift":
        raise RuntimeError("random labelling entered the random-shift analysis")
    if result["simulated_curves"].shape != (n_shifts, len(distances)):
        raise RuntimeError("shift ensemble has the wrong shape")
    if not np.isfinite(result["observed_curve"]).all():
        raise RuntimeError("cross-K curve is not finite")
    if not np.isfinite(result["erl_p"]) or not (0.0 <= result["erl_p"] <= 1.0):
        raise RuntimeError("ERL p-value is outside [0, 1]")
    mean_delta = float(result["mean_delta_k"])
    return {
        "cluster_A": int(cluster_a),
        "cluster_B": int(cluster_b),
        "n_A": int(len(coordinates_a)),
        "n_B": int(len(coordinates_b)),
        "mean_centered_cross_k": mean_delta,
        "centered_cross_k_sign": classify_centered_sign(mean_delta),
        "erl_p_value": float(result["erl_p"]),
        "erl_p_lower": float(result["erl_p_lower"]),
        "erl_p_upper": float(result["erl_p_upper"]),
        "significant_raw": bool(result["erl_reject_005"]),
        "number_of_shifts": int(n_shifts),
        "window_id": WINDOW_ID,
        "distance_grid_id": DISTANCE_GRID_ID,
        "edge_correction": True,
        "edge_sample_count": int(edge_sample_count),
        "random_seed": int(seed),
        "runtime_seconds": float(time.perf_counter() - started),
        "validation_status": "ok",
        "warning_flags": ";".join(warnings) or "none",
        "observed_curve": np.asarray(result["observed_curve"], dtype=float).copy(),
        "lower_global_band": np.asarray(result["lower_global_band"], dtype=float).copy(),
        "upper_global_band": np.asarray(result["upper_global_band"], dtype=float).copy(),
        "mean_delta_k": mean_delta,
    }


def pair_result_row(result: dict) -> dict:
    """Scalar fields for the pairwise table, excluding the stored curves."""
    return {
        key: result[key]
        for key in result
        if key not in {"observed_curve", "lower_global_band", "upper_global_band", "mean_delta_k"}
    }


def checkpoint_path(
    checkpoint_directory: Path, cluster_a: int, cluster_b: int, n_shifts: int | None = None
) -> Path:
    if n_shifts is None:
        return checkpoint_directory / f"pair_{int(cluster_a)}_{int(cluster_b)}.json"
    return checkpoint_directory / f"pair_{int(cluster_a)}_{int(cluster_b)}_M{int(n_shifts)}.json"


def save_pair_outputs(result: dict, distances: np.ndarray, paths: dict[str, Path]) -> None:
    """Write the pair row, the observed centred curve, and the ERL envelope."""
    row = pair_result_row(result)
    n_shifts = int(result["number_of_shifts"])
    checkpoint_path(paths["checkpoints"], result["cluster_A"], result["cluster_B"], n_shifts).write_text(
        json.dumps(row, indent=2, sort_keys=True)
    )
    stem = f"pair_{result['cluster_A']}_{result['cluster_B']}_M{n_shifts}"
    np.savez(
        paths["curves"] / f"{stem}.npz",
        distances=np.asarray(distances, dtype=float),
        observed=result["observed_curve"],
        centred=result["observed_curve"] - ball_volume(distances),
    )
    np.savez(
        paths["envelopes"] / f"{stem}.npz",
        distances=np.asarray(distances, dtype=float),
        lower=result["lower_global_band"],
        upper=result["upper_global_band"],
    )


def load_completed_pairs(checkpoint_directory: Path, n_shifts: int | None = None) -> set[tuple[int, int]]:
    completed = set()
    for path in checkpoint_directory.glob("pair_*.json"):
        payload = json.loads(path.read_text())
        if n_shifts is not None and int(payload.get("number_of_shifts", -1)) != int(n_shifts):
            continue
        completed.add((int(payload["cluster_A"]), int(payload["cluster_B"])))
    return completed


def assemble_pairwise_table(checkpoint_directory: Path, n_shifts: int | None = None) -> pd.DataFrame:
    """Pairwise results at one shift count, with Benjamini–Hochberg q-values."""
    rows = []
    for path in sorted(checkpoint_directory.glob("pair_*.json")):
        payload = json.loads(path.read_text())
        if n_shifts is not None and int(payload.get("number_of_shifts", -1)) != int(n_shifts):
            continue
        rows.append(payload)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    table = table.sort_values(["cluster_A", "cluster_B"]).reset_index(drop=True)
    table["fdr_q_value"] = benjamini_hochberg(table["erl_p_value"].to_numpy())
    table["significant_fdr"] = table["fdr_q_value"] <= 0.05
    return table


def sign_significance_class(sign: str, significant: bool) -> str:
    """Joint class of mean-ΔK sign and the raw ERL decision at α = 0.05."""
    if sign == "near_zero":
        return "near_zero_significant" if significant else "near_zero_nonsignificant"
    if sign == "positive":
        return "positive_significant" if significant else "positive_nonsignificant"
    if sign == "negative":
        return "negative_significant" if significant else "negative_nonsignificant"
    return "undefined"
