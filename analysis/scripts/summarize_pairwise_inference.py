"""Summarize the 10,440 neuronal toroidal-shift ERL tests.

Applies BH and BY to the conservative p-values from the pair screen and
writes the sorted thresholds used in the multiplicity plot. The optional
curve-array step collects per-pair outputs for figure rendering.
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
from scipy.stats import false_discovery_control  # noqa: E402

from brainstem_patterns.spatial_summaries import adjust_pvalues, corrected_saved_envelope  # noqa: E402

SCREEN = ROOT / "results/neuronal/pair_screen"
OUTPUT = ROOT / "results/neuronal/inference"


def rebuild_curve_array(table: pd.DataFrame, output: Path) -> None:
    observed, centered, lower, upper = [], [], [], []
    radii = None
    for row in table.itertuples(index=False):
        stem = f"pair_{row.cluster_A}_{row.cluster_B}_M999.npz"
        with np.load(SCREEN / "curves" / stem) as curves, np.load(SCREEN / "envelopes" / stem) as envelope:
            current_radii = np.asarray(curves["distances"], float)
            if radii is None:
                radii = current_radii
            elif not np.array_equal(radii, current_radii):
                raise AssertionError(f"Radius grid changed for {stem}")
            lo, hi = corrected_saved_envelope(
                curves["observed"], envelope["lower"], envelope["upper"], row.erl_p_upper)
            observed.append(curves["observed"])
            centered.append(curves["centred"])
            lower.append(lo)
            upper.append(hi)
    (output / "arrays").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "arrays/all_pairs_curves_envelopes_v2_M999.npz",
                        cluster_A=table.cluster_A.to_numpy(), cluster_B=table.cluster_B.to_numpy(),
                        radii=radii, observed=observed, centered=centered,
                        lower=lower, upper=upper)


def run(output: Path = OUTPUT, rebuild_curves: bool = False) -> dict:
    source = SCREEN / "pairwise/all_cluster_pairs_results.csv"
    table = pd.read_csv(source).sort_values(["cluster_A", "cluster_B"]).reset_index(drop=True)
    if len(table) != 10440 or table.duplicated(["cluster_A", "cluster_B"]).any():
        raise AssertionError("The screen must contain each of the 10,440 unordered pairs once")
    table = table.rename(columns={
        "erl_p_value": "historical_erl_score",
        "significant_raw": "historical_raw_reject",
        "significant_fdr": "historical_bh_reject",
        "fdr_q_value": "historical_bh_adjusted",
    })
    table["conservative_erl_p_v2"] = table.erl_p_upper
    summaries = []
    for method in ("bh", "by"):
        adjusted, rejected, step_rank = adjust_pvalues(table.conservative_erl_p_v2, method, .05)
        reference = false_discovery_control(table.conservative_erl_p_v2.to_numpy(), method=method)
        if not np.allclose(adjusted, reference, atol=1e-13, rtol=1e-12):
            raise AssertionError(f"{method.upper()} adjustment differs from SciPy")
        table[f"{method}_adjusted_v2"] = adjusted
        table[f"{method}_reject_v2"] = rejected
        summaries.append(dict(method=method, family_size=len(table),
                              rejections=int(rejected.sum()), k=step_rank))
    table["raw_reject_v2"] = table.conservative_erl_p_v2 <= .05
    table["inference_version"] = "conservative_erl_v2"
    counts = (int(table.raw_reject_v2.sum()), int(table.bh_reject_v2.sum()),
              int(table.by_reject_v2.sum()))
    if counts != (1836, 242, 0):
        raise AssertionError(f"Unexpected neuronal screen counts: {counts}")

    (output / "pairwise").mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "pairwise/all_pairs_inference_v2_M999.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "pairwise/multiple_testing_summary.csv", index=False)
    ordered = table.sort_values(["conservative_erl_p_v2", "cluster_A", "cluster_B"]).copy()
    ordered["rank"] = np.arange(1, len(ordered) + 1)
    ordered["bh_threshold"] = .05 * ordered["rank"] / len(ordered)
    ordered["by_threshold"] = ordered.bh_threshold / np.sum(1 / np.arange(1, len(ordered) + 1))
    ordered.to_csv(output / "pairwise/bh_sorted_thresholds.csv", index=False)
    if rebuild_curves:
        rebuild_curve_array(table, output)
    summary = dict(tests=len(table), nominal=counts[0], bh=counts[1], by=counts[2],
                   nominal_target=.05, shifts_per_pair=999,
                   curve_array_rebuilt=rebuild_curves)
    (output / "pairwise/multiple_testing_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rebuild-curves", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.rebuild_curves), indent=2))
