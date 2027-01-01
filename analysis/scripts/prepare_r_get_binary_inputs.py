#!/usr/bin/env python3
"""Export exact float64 curve arrays for comparison with R GET.

Reading decimal CSV values can change the last binary digit of a number.
The binary files preserve the NumPy values in row-major order, with the
observed curve first.
"""
from pathlib import Path
import hashlib
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
OUT = ROOT.parent / "results/verification/r_get"
INPUT = ROOT.parent / "data/validation_inputs"


def main():
    target = OUT / "exact_inputs"
    target.mkdir(exist_ok=True)
    rows = []
    for item in pd.read_csv(OUT / "case_manifest.csv").itertuples():
        csv = np.loadtxt(OUT / f"{item.case}_curves.csv", delimiter=",")
        if item.case == "hand_tie":
            original = np.loadtxt(INPUT / "erl_tie_counterexample_curves.csv", delimiter=",")
        else:
            with np.load(INPUT / f"{item.case}_audit_ensemble.npz") as z:
                original = z["curves"]
        if not np.array_equal(csv, original):
            raise AssertionError(f"Prepared CSV differs from original Python ensemble: {item.case}")
        payload = np.asarray(original, dtype="<f8", order="C").tobytes(order="C")
        path = target / f"{item.case}_curves.f64"
        if path.exists() and path.read_bytes() != payload:
            raise RuntimeError(f"Refusing to replace different binary input: {path}")
        if not path.exists():
            path.write_bytes(payload)
        rows.append(dict(case=item.case, curves=item.curves, radii=item.radii,
                         dtype="little_endian_float64", layout="row_major_observed_first",
                         bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    pd.DataFrame(rows).to_csv(target / "manifest.csv", index=False)
    print(f"Prepared {len(rows)} exact binary inputs from original audit ensembles.")


if __name__ == "__main__":
    main()
