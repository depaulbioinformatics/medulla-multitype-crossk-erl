"""Compare shift and label decisions across repeated controlled patterns.

For each of three generators, test 200 realizations with 199 randomizations
per reference model. The resulting frequencies describe these generators;
they do not calibrate a reference model for sectioned MERFISH tissue.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_experiments import ANALYSIS, cases  # noqa: E402
from brainstem_patterns.null_compare import LABEL_SEED_OFFSET  # noqa: E402
from brainstem_patterns.nulls import random_label_envelope, random_shift_envelope  # noqa: E402
from brainstem_patterns.reference_checks import reference_erl  # noqa: E402
from brainstem_patterns.windows import t_grid  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
import numpy as np  # noqa: E402

OUT = ANALYSIS.parent / "results/controlled/repeated_realizations/three_generators_200"
SEEDS = range(1000, 1200)
N_RANDOMIZATIONS = 199
EDGE_SAMPLES = 200
N_POINTS = 80
SELECTED = ("independent", "clustered_colocated", "separated")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = OUT / "realization_results.csv"
    existing = []
    if rows_path.exists():
        with rows_path.open(newline="") as stream:
            existing = list(csv.DictReader(stream))
    done = {(int(row["generator_seed"]), row["configuration"])
            for row in existing}
    fieldnames = ["generator_seed", "configuration", "n_A", "n_B", "n_randomizations",
                  "edge_samples", "radius_count", "shift_seed", "label_seed",
                  "toroidal_shift_p", "random_label_p", "shift_reject_005",
                  "label_reject_005", "decision_disagreement"]
    assert all(set(row) == set(fieldnames) for row in existing)
    with rows_path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not existing:
            writer.writeheader()
        for seed in SEEDS:
            all_cases = cases(seed, N_POINTS, False)
            for index, case in enumerate(all_cases):
                if case.name not in SELECTED or (seed, case.name) in done:
                    continue
                radii = t_grid(case.window, n_distances=20)
                shift_seed = seed + 100 * index
                label_seed = shift_seed + LABEL_SEED_OFFSET
                shift = random_shift_envelope(case.a, case.b, radii, case.window,
                                              n_shifts=N_RANDOMIZATIONS,
                                              seed=shift_seed, edge=True,
                                              n_mc=EDGE_SAMPLES)
                label = random_label_envelope(case.a, case.b, radii, case.window,
                                              n_perms=N_RANDOMIZATIONS,
                                              seed=label_seed, edge=True,
                                              n_mc=EDGE_SAMPLES)
                shift_p = float(reference_erl(np.vstack((shift["observed"],
                                                         shift["sims"]))) ["upper"][0])
                label_p = float(reference_erl(np.vstack((label["observed"],
                                                         label["sims"]))) ["upper"][0])
                shift_reject = shift_p <= .05
                label_reject = label_p <= .05
                writer.writerow(dict(generator_seed=seed, configuration=case.name,
                                     n_A=len(case.a), n_B=len(case.b),
                                     n_randomizations=N_RANDOMIZATIONS,
                                     edge_samples=EDGE_SAMPLES,
                                     radius_count=len(radii),
                                     shift_seed=shift_seed, label_seed=label_seed,
                                     toroidal_shift_p=shift_p, random_label_p=label_p,
                                     shift_reject_005=int(shift_reject),
                                     label_reject_005=int(label_reject),
                                     decision_disagreement=int(shift_reject != label_reject)))
                stream.flush()
            if (seed - SEEDS.start + 1) % 10 == 0:
                print(f"completed {seed - SEEDS.start + 1}/{len(SEEDS)} seeds", flush=True)
    with rows_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(SEEDS) * len(SELECTED)
    assert len({(int(row["generator_seed"]), row["configuration"]) for row in rows}) == len(rows)
    summary_rows = []
    for config in SELECTED:
        subset = [row for row in rows if row["configuration"] == config]
        assert len(subset) == len(SEEDS)
        for outcome, field in (("toroidal_shift", "shift_reject_005"),
                               ("random_label", "label_reject_005"),
                               ("decision_disagreement", "decision_disagreement")):
            count = sum(int(row[field]) for row in subset)
            interval = binomtest(count, len(subset)).proportion_ci(confidence_level=.95,
                                                                   method="wilson")
            summary_rows.append(dict(configuration=config, outcome=outcome,
                                     independent_realizations=len(subset),
                                     count=count, fraction=count/len(subset),
                                     wilson_95_lower=interval.low,
                                     wilson_95_upper=interval.high))
    summary_path = OUT / "summary_table.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    sources = [ANALYSIS / "brainstem_patterns/toys.py", ANALYSIS / "brainstem_patterns/estimators.py",
               ANALYSIS / "brainstem_patterns/nulls.py", ANALYSIS / "brainstem_patterns/reference_checks.py",
               ANALYSIS / "brainstem_patterns/windows.py"]
    metadata = {"status": "completed independent-realization comparison",
                "generator_seeds": [SEEDS.start, SEEDS.stop - 1],
                "independent_realizations_per_configuration": len(SEEDS),
                "configurations": SELECTED, "n_points_per_population": N_POINTS,
                "randomizations_per_model": N_RANDOMIZATIONS,
                "edge_samples": EDGE_SAMPLES, "radius_count": 20,
                "spatial_units": "synthetic generator units",
                "scope": "Generator-specific decision frequencies; not tissue-null calibration or donor-level inference",
                "realization_results_sha256": sha(rows_path),
                "summary_table_sha256": sha(summary_path),
                "source_sha256": {str(p.relative_to(ANALYSIS.parent)): sha(p) for p in sources}}
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summary_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
