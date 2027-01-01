"""Screen neuronal cluster pairs with a toroidal-shift ERL test.

``full`` scores all 10,440 unordered pairs with 999 shifts per pair. Checkpoints
allow an interrupted run to resume. ``example`` scores one pair with a small
simulation count so readers can see the calculation without waiting for the
full screen; its output is kept separate from the 999-shift results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))

import config
from brainstem_patterns.cluster_pairs import (
    DISTANCE_GRID_ID,
    WINDOW_ID,
    assemble_pairwise_table,
    load_completed_pairs,
    pair_seed,
    run_one_pair,
    sample_window,
    save_pair_outputs,
    unique_cluster_ids,
    unordered_pairs,
    write_manifest,
)
from brainstem_patterns.io_merfish import extract_cluster, load_clusters
from brainstem_patterns.windows import t_grid

MASTER_SEED = 42
N_SHIFTS = 999
EDGE_SAMPLES = 500
N_RADII = 20
MAX_RADIUS_WINDOW_FRACTION = 0.25
ALPHA = 0.05


def output_paths(root: Path) -> dict[str, Path]:
    """Create the files consumed by the neuronal summary stage."""
    paths = {name: root / name for name in ("checkpoints", "curves", "envelopes", "pairwise", "config")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def screen(
    pairs: list[tuple[int, int]], *, n_shifts: int, output: Path, complete_screen: bool
) -> pd.DataFrame:
    """Score specified pairs with the same estimator and seed rule as the paper."""
    table = load_clusters(config.CLUSTER_CSV)
    window = sample_window(table)
    radii = t_grid(window, N_RADII, MAX_RADIUS_WINDOW_FRACTION)
    paths = output_paths(output)
    write_manifest(
        paths["config"] / "screen_config.json",
        {
            "pairs": len(pairs),
            "shifts_per_pair": n_shifts,
            "edge_samples": EDGE_SAMPLES,
            "radii": radii.tolist(),
            "window_id": WINDOW_ID,
            "distance_grid_id": DISTANCE_GRID_ID,
            "master_seed": MASTER_SEED,
            "seed_rule": "pair_seed(master_seed, cluster_A, cluster_B)",
            "alpha": ALPHA,
            "complete_screen": complete_screen,
        },
    )

    completed = load_completed_pairs(paths["checkpoints"], n_shifts=n_shifts)
    for index, (cluster_a, cluster_b) in enumerate(pairs, start=1):
        stem = f"pair_{cluster_a}_{cluster_b}_M{n_shifts}.npz"
        if ((cluster_a, cluster_b) in completed
                and (paths["curves"] / stem).exists()
                and (paths["envelopes"] / stem).exists()):
            continue
        result = run_one_pair(
            extract_cluster(table, cluster_a),
            extract_cluster(table, cluster_b),
            window,
            radii,
            cluster_a=cluster_a,
            cluster_b=cluster_b,
            n_shifts=n_shifts,
            seed=pair_seed(MASTER_SEED, cluster_a, cluster_b),
            edge_sample_count=EDGE_SAMPLES,
            alpha=ALPHA,
        )
        save_pair_outputs(result, radii, paths)
        if index % 25 == 0 or index == len(pairs):
            print(f"{index}/{len(pairs)}: pair {cluster_a}-{cluster_b}", flush=True)
            (paths["checkpoints"] / "progress.json").write_text(
                json.dumps({"processed": index, "total": len(pairs), "last_pair": [cluster_a, cluster_b]})
            )

    results = assemble_pairwise_table(paths["checkpoints"], n_shifts=n_shifts)
    if complete_screen:
        if len(results) != len(pairs):
            raise RuntimeError(f"Expected {len(pairs)} pair results, found {len(results)}")
        results.to_csv(paths["pairwise"] / "all_cluster_pairs_results.csv", index=False)
        results.to_csv(paths["pairwise"] / f"all_cluster_pairs_results_M{n_shifts}.csv", index=False)
    else:
        results.to_csv(paths["pairwise"] / "example_pair_result.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("full", "example"))
    parser.add_argument("--pair", nargs=2, type=int, metavar=("A", "B"), default=(3, 15),
                        help="cluster IDs for example mode (default: 3 15)")
    parser.add_argument("--shifts", type=int, default=9,
                        help="shifts for example mode only (default: 9)")
    parser.add_argument("--output", type=Path,
                        help="example output directory (default: results/neuronal/examples/pair_screen)")
    args = parser.parse_args()
    table = load_clusters(config.CLUSTER_CSV)
    ids = unique_cluster_ids(table)
    if args.mode == "full":
        if args.output is not None or args.shifts != 9 or tuple(args.pair) != (3, 15):
            parser.error("--pair, --shifts and --output apply only to example mode")
        pairs = unordered_pairs(ids)
        if len(pairs) != 10440:
            raise RuntimeError(f"Expected 10,440 pairs from 145 clusters, found {len(pairs)}")
        screen(pairs, n_shifts=N_SHIFTS, output=config.PAIR_SCREEN_DIR, complete_screen=True)
    else:
        pair = tuple(sorted(args.pair))
        if pair[0] == pair[1] or any(cluster not in ids for cluster in pair):
            parser.error("example pair must contain two distinct cluster IDs from the data")
        if args.shifts < 1:
            parser.error("--shifts must be positive")
        destination = args.output or ANALYSIS.parent / "results/neuronal/examples/pair_screen"
        result = screen([pair], n_shifts=args.shifts, output=destination, complete_screen=False)
        print(result[["cluster_A", "cluster_B", "erl_p_upper", "mean_centered_cross_k"]].to_string(index=False))


if __name__ == "__main__":
    main()
