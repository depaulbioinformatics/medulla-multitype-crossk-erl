"""Recompute up to 541 preselected neuronal pairs with 9,999 shifts.

The pair list and random seeds are recorded in
results/neuronal/sensitivity/selected_9999_historical.csv. This subset
checks sensitivity to the number of shifts. BH and BY for the full family
of 10,440 pairs use the separate 999-shift screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS.parent
sys.path.insert(0, str(ANALYSIS))

import config  # noqa: E402
from brainstem_patterns.cluster_pairs import run_one_pair, sample_window  # noqa: E402
from brainstem_patterns.io_merfish import extract_cluster, load_clusters  # noqa: E402
from brainstem_patterns.windows import t_grid  # noqa: E402

TARGETS = ROOT / "results/neuronal/sensitivity/selected_9999_historical.csv"
OUTPUT = ROOT / "results/neuronal/sensitivity/recomputed_9999"
SHIFTS = 9999
EDGE_SAMPLES = 500


def run(pairs: list[tuple[int, int]], targets: pd.DataFrame) -> pd.DataFrame:
    neurons = load_clusters(config.CLUSTER_CSV)
    window = sample_window(neurons)
    radii = t_grid(window, n_distances=20, fraction=.25)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = targets.set_index(["cluster_A", "cluster_B"])

    for index, (cluster_a, cluster_b) in enumerate(pairs, start=1):
        path = OUTPUT / f"pair_{cluster_a}_{cluster_b}_M{SHIFTS}.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved["shifts"] == SHIFTS and saved["edge_samples"] == EDGE_SAMPLES:
                print(f"{index}/{len(pairs)} reused {cluster_a}–{cluster_b}", flush=True)
                continue
        seed = int(selection.loc[(cluster_a, cluster_b), "shift_seed_9999"])
        result = run_one_pair(
            extract_cluster(neurons, cluster_a), extract_cluster(neurons, cluster_b),
            window, radii, cluster_a=cluster_a, cluster_b=cluster_b,
            n_shifts=SHIFTS, seed=seed, edge_sample_count=EDGE_SAMPLES, alpha=.05)
        record = {
            "cluster_A": cluster_a, "cluster_B": cluster_b,
            "n_A": result["n_A"], "n_B": result["n_B"],
            "shifts": SHIFTS, "edge_samples": EDGE_SAMPLES,
            "radius_count": len(radii), "shift_seed": seed,
            "conservative_p_plus": result["erl_p_upper"],
            "nominal_reject_005": bool(result["erl_p_upper"] <= .05),
            "mean_centered_cross_k": result["mean_centered_cross_k"],
            "selection_reason": str(selection.loc[(cluster_a, cluster_b), "selection_reason"]),
        }
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"{index}/{len(pairs)} {cluster_a}–{cluster_b}: p+={record['conservative_p_plus']:.4f}",
              flush=True)

    records = [json.loads(path.read_text()) for path in sorted(OUTPUT.glob(f"pair_*_M{SHIFTS}.json"))]
    table = pd.DataFrame(records).sort_values(["cluster_A", "cluster_B"])
    table.to_csv(OUTPUT / "completed_pairs.csv", index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pair", nargs=2, type=int, metavar=("A", "B"))
    selection.add_argument("--all-selected", action="store_true")
    args = parser.parse_args()

    targets = pd.read_csv(TARGETS)
    if len(targets) != 541 or targets.duplicated(["cluster_A", "cluster_B"]).any():
        raise ValueError("Expected 541 distinct selected pairs")
    available = set(zip(targets.cluster_A.astype(int), targets.cluster_B.astype(int)))
    if args.pair:
        pair = tuple(args.pair)
        if pair not in available:
            raise ValueError(f"Pair {pair} is not in the historical 9,999-shift subset")
        pairs = [pair]
    else:
        pairs = sorted(available)
    result = run(pairs, targets)
    print(f"Saved {len(result)} completed selected-pair records in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
