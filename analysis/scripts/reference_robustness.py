"""Check selected reference-model decisions at generator seeds 43–45.

The five selected configurations are generated again at each seed to show
whether their whole-curve decisions change from the seed-42 examples.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from controlled_experiments import OUTPUT_ROOT, cases, run_case

OUT = OUTPUT_ROOT.parent / "sensitivity/reference_robustness_seeds_43_45"
SELECTED = {"independent", "clustered_colocated", "clustered_independent",
            "separated", "multilobe_beside"}


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, manifests = [], []
    for seed in (43, 44, 45):
        seed_dir = OUT / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for index, case in enumerate(cases(seed, 80, True)):
            if case.name not in SELECTED:
                continue
            result, _, manifest = run_case(case, index, 999, 500, seed, seed_dir)
            rows.extend(result)
            manifests.append(dict(generator_seed=seed, **manifest))
            print(f"seed {seed} {case.name}: shift {result[0]['conservative_erl_p']:.3f}, "
                  f"label {result[1]['conservative_erl_p']:.3f}", flush=True)
    save_csv(OUT / "experiment_results.csv", rows)
    save_csv(OUT / "case_manifest.csv", manifests)
    summary = dict(independent_seeds=[43, 44, 45], cases_per_seed=len(SELECTED),
                   model_tests=len(rows), n_simulations_per_model=999, edge_samples=500,
                   status="independent-realization spot check; too few seeds for rejection-rate claims")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
