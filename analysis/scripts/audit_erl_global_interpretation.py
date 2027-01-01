"""Verify four ERL envelopes against their Monte Carlo curve ensembles.

The curves are read from the controlled-experiment output; this check
recalculates their ranks and envelope boundaries.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ANALYSIS.parent / "results/figures/data/.matplotlib_cache")
sys.path.insert(0, str(ANALYSIS))

from brainstem_patterns.erl import average_ranks, extreme_rank_length_scores  # noqa: E402
from brainstem_patterns.estimators import ball_volume  # noqa: E402
from brainstem_patterns.reference_checks import reference_erl  # noqa: E402


def main() -> None:
    source = ANALYSIS.parent / "results/controlled/single_realization/full_all_12_seed_42"
    panel = pd.read_csv(ANALYSIS.parent / "results/figures/data/Figure4_Controlled_Reference_Model_Global_Envelopes_panel_data.csv")
    audit = []
    rng = np.random.default_rng(20261204)
    models = (("toroidal_shift", "observed", "shift_simulations"),
              ("random_label", "label_observed", "label_simulations"))
    for case in ("clustered_colocated", "separated"):
        with np.load(source / f"{case}_curves.npz") as archive:
            radii = archive["radii"]
            for model, observed_key, simulations_key in models:
                curves = np.vstack((archive[observed_key], archive[simulations_key]))
                assert curves.shape == (1000, 20)
                result = reference_erl(curves, alpha=.05)
                permutation = rng.permutation(len(curves))
                reordered = reference_erl(curves[permutation], alpha=.05)
                assert np.array_equal(reordered["scores"], result["scores"][permutation])
                assert np.array_equal(reordered["upper"], result["upper"][permutation])
                assert np.array_equal(reordered["retained"], result["retained"][permutation])
                assert np.array_equal(reordered["lo"], result["lo"])
                assert np.array_equal(reordered["hi"], result["hi"])

                # Compare the vectorized result with pointwise midranks and
                # lexicographic ERL ordering. Report the upper tie probability
                # for a conservative p-value, rather than the midscore.
                pointwise = np.column_stack([average_ranks(curves[:, j]) for j in range(20)])
                two_sided = np.minimum(pointwise, len(curves) + 1 - pointwise)
                vectors, original_scores = extreme_rank_length_scores(two_sided)
                assert np.array_equal(vectors, result["vectors"])
                assert np.array_equal(original_scores, result["scores"])

                kept = result["retained"]
                rejected = result["upper"] <= .05
                outside = np.any((curves < result["lo"]) | (curves > result["hi"]), axis=1)
                assert int(kept.sum()) == 950
                assert int(rejected.sum()) == int(outside.sum()) == 50
                assert np.array_equal(rejected, ~kept)
                assert np.array_equal(outside, rejected)

                displayed = panel.loc[panel.configuration.eq(case) & panel.reference_model.eq(model)]
                assert len(displayed) == 20
                assert np.allclose(displayed.radius_synthetic_units, radii)
                assert np.allclose(displayed.erl_lower_centered_crossk,
                                   result["lo"] - ball_volume(radii))
                assert np.allclose(displayed.erl_upper_centered_crossk,
                                   result["hi"] - ball_volume(radii))
                assert np.allclose(displayed.conservative_erl_p, result["upper"][0])
                audit.append({"configuration": case, "reference_model": model,
                              "curves": len(curves), "retained": int(kept.sum()),
                              "rejected": int(rejected.sum()), "outside_band": int(outside.sum()),
                              "row_permutation_equivariant": True,
                              "observed_p_plus": float(result["upper"][0]),
                              "observed_outside_band": bool(outside[0])})
    # A cutoff tie can only increase retention; row labels cannot break it.
    tied = reference_erl(np.ones((1000, 3)), alpha=.05)
    assert tied["retained"].all() and np.all(tied["upper"] == 1.0)
    assert np.all(tied["lo"] == tied["hi"])
    report = {"status": "PASS", "alpha": .05, "radius_count": 20,
              "interpretation": "The row-permutation-equivariant selection retains at least 950 of "
                                "1000 curves. A crossing implies exclusion and conservative ERL rejection; "
                                "crossing and rejection coincide in the four saved ensembles. "
                                "The probability bound requires exchangeability under the reference model.",
              "complete_tie_retained": 1000,
              "panels": audit}
    destination = ANALYSIS.parent / "results/audits/erl_global_interpretation_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
