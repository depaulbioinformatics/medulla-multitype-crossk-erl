"""Check generator settings, seeds, and coordinates against recorded outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS / "scripts"))

from controlled_experiments import cases  # noqa: E402
from brainstem_patterns.null_compare import LABEL_SEED_OFFSET  # noqa: E402
from brainstem_patterns.windows import t_grid  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


DOCUMENTATION_UPDATES = {
    "analysis/brainstem_patterns/toys.py": "toy_generator_documentation_update",
    "analysis/brainstem_patterns/estimators.py": "estimator_documentation_update",
    "analysis/brainstem_patterns/reference_checks.py": "erl_checker_documentation_update",
}


def check_source_fingerprints(metadata: dict, key: str) -> list[str]:
    """Check source hashes, allowing only recorded documentation changes."""
    documented = []
    for source, original_digest in metadata[key].items():
        current_digest = sha(ANALYSIS.parent / source)
        if current_digest == original_digest:
            continue
        update = metadata[DOCUMENTATION_UPDATES[source]]
        assert update["source_sha256_at_run"] == original_digest, source
        assert update["current_source_sha256"] == current_digest, source
        documented.append(source)
    return documented


def main() -> None:
    full = ANALYSIS.parent / "results/controlled/single_realization/full_all_12_seed_42"
    repeat = ANALYSIS.parent / "results/controlled/repeated_realizations/three_generators_200"
    full_meta = json.loads((full / "summary.json").read_text())
    repeat_meta = json.loads((repeat / "summary.json").read_text())
    assert (full_meta["profile"], full_meta["configurations"],
            full_meta["n_simulations_per_model"], full_meta["edge_samples"],
            full_meta["n_points_per_population"], full_meta["generator_seed"],
            full_meta["radius_count"]) == ("full", 12, 999, 500, 80, 42, 20)
    documented_full = check_source_fingerprints(full_meta, "original_source_fingerprints")
    documented_repeat = check_source_fingerprints(repeat_meta, "source_sha256")
    assert documented_full == documented_repeat

    generated = cases(seed=42, n_points=80, include_extended=True)
    manifests = rows(full / "case_manifest.csv")
    assert len(generated) == len(manifests) == 12
    assert {case.name for case in generated} == {row["configuration"] for row in manifests}
    for index, (case, row) in enumerate(zip(generated, manifests)):
        assert case.name == row["configuration"]
        assert case.family == row["family"]
        assert case.generator == row["generator"]
        assert case.parameters == json.loads(row["parameters"])
        assert (int(row["n_A"]), int(row["n_B"]), int(row["radius_count"]),
                int(row["n_simulations"]), int(row["edge_samples"]),
                int(row["shift_seed"]), int(row["label_seed"])) == (
                    80, 80, 20, 999, 500, 42 + 100 * index,
                    42 + 100 * index + LABEL_SEED_OFFSET)
        assert LABEL_SEED_OFFSET == 2000
        archive = ANALYSIS.parent / row["saved_arrays"]
        assert sha(archive) == row["saved_arrays_sha256"]
        with np.load(archive) as saved:
            assert np.array_equal(saved["coords_a"], case.a)
            assert np.array_equal(saved["coords_b"], case.b)
            assert np.array_equal(saved["window_lower"], case.window.lower_corner)
            assert np.array_equal(saved["window_upper"], case.window.upper_corner)
            assert np.array_equal(saved["radii"], t_grid(case.window, n_distances=20))
            assert saved["shift_simulations"].shape == (999, 20)
            assert saved["label_simulations"].shape == (999, 20)
    assert (repeat_meta["generator_seeds"],
            repeat_meta["independent_realizations_per_configuration"],
            repeat_meta["n_points_per_population"],
            repeat_meta["randomizations_per_model"],
            repeat_meta["edge_samples"], repeat_meta["radius_count"]) == (
                [1000, 1199], 200, 80, 199, 200, 20)
    assert sha(repeat / "realization_results.csv") == repeat_meta["realization_results_sha256"]
    assert sha(repeat / "summary_table.csv") == repeat_meta["summary_table_sha256"]
    trials = rows(repeat / "realization_results.csv")
    indices = {"independent": 2, "clustered_colocated": 4, "separated": 1}
    assert len(trials) == 600
    assert {(int(row["generator_seed"]), row["configuration"]) for row in trials} == {
        (seed, name) for seed in range(1000, 1200) for name in indices}
    for row in trials:
        seed = int(row["generator_seed"])
        index = indices[row["configuration"]]
        assert (int(row["n_A"]), int(row["n_B"]),
                int(row["n_randomizations"]), int(row["edge_samples"]),
                int(row["radius_count"]), int(row["shift_seed"]),
                int(row["label_seed"])) == (
                    80, 80, 199, 200, 20, seed + 100 * index,
                    seed + 100 * index + LABEL_SEED_OFFSET)
    report = {"status": "PASS", "full_case_coordinates_reproduced": 12,
              "full_reference_ensembles_checked": 24,
              "repeated_result_rows_checked": 600,
              "documented_source_changes": documented_full,
              "scope": "Generator parameters, seeds, saved coordinates, radius grids, "
                       "simulation settings and recorded source hashes; no Monte Carlo rerun"}
    destination = ANALYSIS.parent / "results/audits/generator_reproducibility_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
