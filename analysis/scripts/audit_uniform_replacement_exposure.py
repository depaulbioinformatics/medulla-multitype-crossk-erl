"""Count Gaussian candidates replaced at the cuboid boundary.

The check counts out-of-window Gaussian candidates replaced with uniform
points without changing the generated coordinates or random-number sequence.
It does not rerun the toroidal-shift or random-label tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS / "scripts"))

from controlled_experiments import cases  # noqa: E402
from brainstem_patterns import toys  # noqa: E402


def main() -> None:
    original = toys._clip_to_window
    attempts: list[int] = []

    def traced(coordinates, window, rng):
        attempts.append(int((~window.contains(coordinates)).sum()))
        return original(coordinates, window, rng)

    toys._clip_to_window = traced
    try:
        attempts.clear()
        seed42 = cases(seed=42, n_points=80, include_extended=True)
        assert len(attempts) == 18 and len(seed42) == 12
        assert [case.name for case in seed42] == [
            "strong_overlap", "separated", "independent", "partial_overlap",
            "clustered_colocated", "clustered_independent", "center_and_shell",
            "unequal_spread", "multilobe_between", "multilobe_in_one_lobe",
            "multilobe_beside", "multilobe_separated"]
        index_map = {
            "strong_overlap": (0, 1), "separated": (2, 3),
            "independent": (), "partial_overlap": (4, 5),
            "clustered_colocated": (6, 7),
            "clustered_independent": (6, 8), "center_and_shell": (9,),
            "unequal_spread": (10, 11),
            "multilobe_between": (12, 13, 14),
            "multilobe_in_one_lobe": (12, 13, 15),
            "multilobe_beside": (12, 13, 16),
            "multilobe_separated": (12, 13, 17)}
        seed42_cases = {name: sum(attempts[i] for i in indices)
                        for name, indices in index_map.items()}
        seed42_component_total = sum(attempts)
        repeated_counts = {"independent": [], "clustered_colocated": [],
                           "separated": []}
        for seed in range(1000, 1200):
            attempts.clear()
            generated = cases(seed=seed, n_points=80, include_extended=False)
            assert len(generated) == 7 and len(attempts) == 10
            for name in repeated_counts:
                repeated_counts[name].append(
                    (seed, sum(attempts[i] for i in index_map[name])))
        repeated_summary = {
            name: {"realizations": len(values),
                   "affected_realizations": sum(count > 0 for _, count in values),
                   "out_of_window_gaussian_draws": sum(count for _, count in values),
                   "affected_seeds": [seed for seed, count in values if count > 0]}
            for name, values in repeated_counts.items()}
    finally:
        toys._clip_to_window = original
    report = {"status": "PASS", "seed42_case_replacements": seed42_cases,
              "seed42_unique_component_replacements": seed42_component_total,
              "repeated_200": repeated_summary,
              "scope": "Counts Gaussian candidate points replaced uniformly by the original "
                       "generator; no altered patterns or inferential reruns"}
    destination = ANALYSIS.parent / "results/audits/uniform_replacement_exposure_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
