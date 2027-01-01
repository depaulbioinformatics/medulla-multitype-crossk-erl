"""
null_compare.py — observed ΔK vs random-shift and random-label envelopes.

Random shift: keep both geometries, wrap-translate neighbours.
Random label: keep all coordinates, reshuffle A/B labels (n_A, n_B fixed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .estimators import ball_volume
from .nulls import random_label_envelope, random_shift_envelope
from .plot import curve_two_nulls
from .windows import Cuboid

LABEL_SEED_OFFSET = 2000


def t_outside_band(
    distances: np.ndarray,
    observed: np.ndarray,
    envelope: dict[str, np.ndarray],
    side: str,
) -> list[float]:
    if side == "below":
        mask = np.asarray(observed) < envelope["lower_band"]
    elif side == "above":
        mask = np.asarray(observed) > envelope["upper_band"]
    else:
        raise ValueError("side must be 'below' or 'above'")
    return [float(radius) for radius in np.asarray(distances)[mask]]


def compare_shift_and_label(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    distances: np.ndarray,
    window: Cuboid,
    *,
    case_name: str,
    n_shifts: int = 99,
    n_mc: int = 2500,
    seed: int = 42,
    edge: bool = True,
    figure_path: Path | None = None,
) -> dict:
    shift_envelope = random_shift_envelope(
        coords_a, coords_b, distances, window,
        n_shifts=n_shifts, seed=seed, edge=edge, n_mc=n_mc,
    )
    label_envelope = random_label_envelope(
        coords_a, coords_b, distances, window,
        n_perms=n_shifts, seed=seed + LABEL_SEED_OFFSET, edge=edge, n_mc=n_mc,
    )
    observed = shift_envelope["observed"]
    if figure_path is not None:
        curve_two_nulls(
            distances, observed, shift_envelope, label_envelope,
            title=case_name, path=figure_path,
        )
    return {
        "case": case_name,
        "n_t": int(len(distances)),
        "n_below_shift": int(np.sum(observed < shift_envelope["lower_band"])),
        "n_above_shift": int(np.sum(observed > shift_envelope["upper_band"])),
        "n_below_label": int(np.sum(observed < label_envelope["lower_band"])),
        "n_above_label": int(np.sum(observed > label_envelope["upper_band"])),
        "t_below_shift": t_outside_band(distances, observed, shift_envelope, "below"),
        "t_above_shift": t_outside_band(distances, observed, shift_envelope, "above"),
        "t_below_label": t_outside_band(distances, observed, label_envelope, "below"),
        "t_above_label": t_outside_band(distances, observed, label_envelope, "above"),
        "mean_k_minus_v": float((observed - ball_volume(distances)).mean()),
        "shift_envelope": shift_envelope,
        "label_envelope": label_envelope,
    }
