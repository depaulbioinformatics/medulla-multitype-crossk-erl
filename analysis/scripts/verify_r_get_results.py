#!/usr/bin/env python3
"""Compare R GET outputs with the Python ERL calculations."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from brainstem_patterns.reference_checks import reference_erl

REPOSITORY = ROOT.parent
OUT = REPOSITORY / "results/verification/r_get"
EXACT = OUT / "binary_exact"
INPUT = ROOT.parent / "data/validation_inputs"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    checks = []
    def check(name, ok, detail=""):
        checks.append(dict(check=name, status="PASS" if ok else "FAIL", detail=str(detail)))
        pd.DataFrame(checks).to_csv(OUT / "R_GET_python_verification.csv", index=False)
        if not ok:
            raise AssertionError(f"{name}: {detail}")
    metadata = pd.read_csv(EXACT / "R_GET_run_metadata.csv").iloc[0]
    check("R_binary_run_completed", metadata.status == "PASS" and metadata.input_format == "little_endian_float64")
    for run_dir in (OUT, EXACT):
        check("R_run_completed_" + run_dir.name, pd.read_csv(run_dir / "R_GET_run_metadata.csv").status.eq("PASS").all())
        inputs = pd.read_csv(run_dir / "R_GET_execution_inputs_md5.csv")
        check("R_inputs_unchanged_" + run_dir.name, all(digest(ROOT / r.path, "md5") == r.md5 for r in inputs.itertuples()))
    manifest = pd.read_csv(OUT / "case_manifest.csv")
    result = pd.read_csv(EXACT / "R_GET_execution_results.csv")
    check("all_cases_present_once", len(result) == len(manifest) == 15 and not result.case.duplicated().any() and set(result.case) == set(manifest.case))
    result = result.set_index("case")
    csv_result = pd.read_csv(OUT / "R_GET_execution_results.csv").set_index("case")
    check("CSV_test_results_pass", len(csv_result) == 15 and csv_result["pass"].all())
    total_curves = 0
    precision_rows = []
    for item in manifest.itertuples():
        curves = np.loadtxt(OUT / f"{item.case}_curves.csv", delimiter=",")
        ref = reference_erl(curves)
        row = result.loc[item.case]
        ordered = pd.read_csv(EXACT / "execution_details" / f"{item.case}_GET_ordering.csv")
        bands = pd.read_csv(EXACT / "execution_details" / f"{item.case}_GET_bands.csv")
        expected_bands = pd.read_csv(OUT / f"{item.case}_reference_bands.csv")
        returned = np.fromfile(EXACT / "execution_details" / f"{item.case}_binary_readback.f64", dtype="<f8").reshape(curves.shape)
        check(item.case + "_binary_transfer_exact", np.array_equal(returned.view(np.uint64), curves.view(np.uint64)))
        csv_parsed = np.fromfile(EXACT / "execution_details" / f"{item.case}_CSV_readback.f64", dtype="<f8").reshape(curves.shape)
        csv_ref = reference_erl(csv_parsed)
        csv_ordered = pd.read_csv(OUT / "execution_details" / f"{item.case}_GET_ordering.csv")
        check(item.case + "_CSV_parser_explanation", np.allclose(csv_ordered.GET_ordering_score, csv_ref["scores"], atol=1e-12, rtol=0))
        differing_scores = int(np.count_nonzero(abs(csv_ordered.GET_ordering_score.to_numpy()-ref["scores"]) > 1e-12))
        # Positive finite Cross-K values here permit direct ordered IEEE-bit ULP distance.
        check(item.case + "_nonnegative_for_ulp_comparison", (curves >= 0).all() and (csv_parsed >= 0).all())
        bits_a, bits_b = curves.view(np.uint64), csv_parsed.view(np.uint64)
        ulps = np.maximum(bits_a, bits_b)-np.minimum(bits_a, bits_b)
        precision_rows.append(dict(case=item.case, CSV_differing_entries=int(np.count_nonzero(csv_parsed != curves)),
                                   CSV_max_absolute_error=float(abs(csv_parsed-curves).max()),
                                   CSV_max_ULPs=int(ulps.max()), CSV_ordering_differences=differing_scores,
                                   exact_binary_ordering_differences=int(np.count_nonzero(abs(ordered.GET_ordering_score-ref["scores"]) > 1e-12)),
                                   CSV_vs_binary_p_absolute_difference=float(abs(csv_result.loc[item.case, "GET_p"]-row.GET_p)),
                                   CSV_vs_binary_retained_differences=int(np.count_nonzero(csv_ordered.GET_retained != ordered.GET_retained))))
        total_curves += len(curves)
        check(item.case + "_p", bool(row["pass"]) and abs(row.GET_p - ref["upper"][0]) < 1e-12 and abs(row.GET_p-item.expected_p) < 1e-12)
        check(item.case + "_complete_ordering", np.array_equal(ordered.curve_index, np.arange(len(curves))) and np.allclose(ordered.GET_ordering_score, ref["scores"], atol=1e-12, rtol=0))
        check(item.case + "_critical_and_retained", abs(row.GET_critical_score-ref["critical"]) < 1e-12 and np.array_equal(ordered.GET_retained, ref["retained"]) and int(row.GET_retained_curves) == int(ref["retained"].sum()))
        check(item.case + "_envelope", len(bands) == item.radii and np.allclose(bands.radius, expected_bands.radius, atol=1e-12, rtol=0) and np.allclose(bands.observed, curves[0], atol=1e-10, rtol=0) and np.allclose(bands.lower, ref["lo"], atol=1e-10, rtol=0) and np.allclose(bands.upper, ref["hi"], atol=1e-10, rtol=0))
    census = pd.read_csv(INPUT / "pairwise_inference_999_shifts.csv")
    multiple = pd.read_csv(EXACT / "R_multiple_testing_all_pairs.csv")
    check("full_family_pair_alignment", len(multiple) == 10440 and np.array_equal(multiple[["cluster_A", "cluster_B"]], census[["cluster_A", "cluster_B"]]))
    for method in ("BH", "BY"):
        check(method + "_values_and_decisions", np.allclose(multiple["R_"+method], census[method.lower()+"_adjusted_v2"], atol=1e-12, rtol=0) and np.array_equal(multiple["R_"+method] <= .05, census[method.lower()+"_reject_v2"]))

    check("saved_reference_inputs_present", len(list(INPUT.glob("*_audit_ensemble.npz"))) == 14
          and (INPUT / "erl_tie_counterexample_curves.csv").is_file())
    precision = pd.DataFrame(precision_rows)
    precision.to_csv(OUT / "CSV_binary_precision_resolution.csv", index=False)
    check("CSV_rounding_does_not_change_test_results", precision.CSV_vs_binary_p_absolute_difference.lt(1e-12).all() and precision.CSV_vs_binary_retained_differences.eq(0).all())

    status = dict(status="EXECUTED_AND_VERIFIED", verified_utc=datetime.now(timezone.utc).isoformat(),
                  R_version=str(metadata.R_version), GET_version=str(metadata.GET_version),
                  executed_utc=str(metadata.started_utc), cases=15, passed=15,
                  curve_orderings_verified=total_curves,
                  input_format="exact little-endian IEEE-754 float64; bitwise R roundtrip verified",
                  CSV_rounding_entries=int(precision.CSV_differing_entries.sum()),
                  CSV_max_ULPs=int(precision.CSV_max_ULPs.max()),
                  CSV_ordering_differences_resolved=int(precision.CSV_ordering_differences.sum()),
                  p_tolerance=1e-12, envelope_tolerance=1e-10,
                  max_p_absolute_error=float(result.p_absolute_error.max()),
                  max_envelope_absolute_error=float(result[["lower_max_error", "upper_max_error"]].to_numpy().max()),
                  full_family_BH_BY_pairs=10440,
                  BH_rejections=int((multiple.R_BH <= .05).sum()), BY_rejections=int((multiple.R_BY <= .05).sum()),
                  max_BH_absolute_error=float(multiple.BH_abs_error.max()),
                  max_BY_absolute_error=float(multiple.BY_abs_error.max()),
                  verification_checks_passed=len(checks),
                  scope="ERL ordering, conservative p-values, cutoff and envelopes on 14 real audit ensembles plus one hand-worked tie case; R p.adjust on all 10440 census p-values.",
                  limitations="Agreement verifies these numerical calculations. It does not validate the tissue observation window, the random-shift model, BH dependence assumptions or biological generalization.")
    evidence = [p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".csv", ".rds", ".txt", ".f64")]
    evidence += [ROOT / "scripts" / name for name in ("run_r_get_verification.R", "verify_r_get_results.py", "install_r_get.R", "prepare_r_get_binary_inputs.py")]
    evidence += list(INPUT.glob("*_audit_ensemble.npz"))
    evidence += [INPUT / "erl_tie_counterexample_curves.csv",
                 INPUT / "pairwise_inference_999_shifts.csv"]
    status["validated_files_sha256"] = {str(p.relative_to(REPOSITORY)): digest(p) for p in sorted(set(evidence))}
    (OUT / "execution_status.json").write_text(json.dumps(status, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in status.items() if k != "validated_files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
