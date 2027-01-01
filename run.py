"""Run analysis, verification, and figure-generation stages."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = {
    "check": [
        ("-m", "unittest", "discover", "-s", "analysis/tests", "-p", "test_*.py", "-q"),
        ("analysis/scripts/audit_generator_reproducibility.py",),
        ("analysis/scripts/audit_manuscript_equations.py",),
        ("analysis/scripts/audit_uniform_replacement_exposure.py",),
    ],
    "figures": [
        ("analysis/scripts/prepare_observed_panels.py",),
        ("analysis/scripts/render_manuscript_panels.py",),
        ("analysis/scripts/render_screen_thresholds.py",),
        ("analysis/scripts/render_reference_model_global_envelopes.py",),
        ("analysis/scripts/audit_erl_global_interpretation.py",),
        ("analysis/scripts/render_observed_pair_interpretation.py",),
    ],
    "controlled": [
        ("analysis/scripts/controlled_experiments.py", "--profile", "full", "--include-extended"),
        ("analysis/scripts/curve_feature_validation.py",),
    ],
    "repeated": [("analysis/scripts/repeated_reference_model_experiment.py",)],
    "robustness": [("analysis/scripts/reference_robustness.py",)],
    "neuronal": [
        ("analysis/scripts/screen_neuronal_cluster_pairs.py", "full"),
        ("analysis/scripts/summarize_pairwise_inference.py", "--rebuild-curves"),
        ("analysis/scripts/analyze_neuronal_increments.py",),
    ],
    "calibration": [("analysis/scripts/uniform_calibration.py",)],
}

STAGES["full"] = [
    command
    for stage in ("controlled", "repeated", "robustness", "neuronal", "calibration", "figures", "check")
    for command in STAGES[stage]
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES,
                        help="'check' verifies results; 'full' recalculates all stages in order")
    stage = parser.parse_args().stage
    for arguments in STAGES[stage]:
        command = [sys.executable, *arguments]
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
