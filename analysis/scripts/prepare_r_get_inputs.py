#!/usr/bin/env python3
"""Prepare Python curve ensembles for independent R GET verification."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from brainstem_patterns.reference_checks import reference_erl
OUT=ROOT.parent/"results/verification/r_get"
INPUT=ROOT.parent/"data/validation_inputs"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]
    cases=sorted(INPUT.glob("*_audit_ensemble.npz"))
    if len(cases) != 14:
        raise ValueError(f"Expected 14 saved audit ensembles, found {len(cases)}")
    for source in cases:
        with np.load(source) as z:
            curves=z["curves"];radii=z["distances"];ref=reference_erl(curves)
        name=source.stem.replace("_audit_ensemble","")
        np.savetxt(OUT/f"{name}_curves.csv",curves,delimiter=",")
        pd.DataFrame(dict(radius=radii,lower=ref["lo"],upper=ref["hi"])).to_csv(OUT/f"{name}_reference_bands.csv",index=False)
        rows.append(dict(case=name,expected_p=float(ref["upper"][0]),ordering_score=float(ref["scores"][0]),curves=len(curves),radii=len(radii)))
    curves=np.loadtxt(INPUT/"erl_tie_counterexample_curves.csv",delimiter=",");ref=reference_erl(curves)
    np.savetxt(OUT/"hand_tie_curves.csv",curves,delimiter=",")
    pd.DataFrame(dict(radius=np.arange(1,21),lower=ref["lo"],upper=ref["hi"])).to_csv(OUT/"hand_tie_reference_bands.csv",index=False)
    rows.append(dict(case="hand_tie",expected_p=.08,ordering_score=.045,curves=100,radii=20))
    pd.DataFrame(rows).to_csv(OUT/"case_manifest.csv",index=False)
    (OUT/"preparation_status.json").write_text(json.dumps(dict(status="PREPARED_NOT_EXECUTED_IN_R",cases=len(rows),
        script="scripts/run_r_get_verification.R",note="Preparation only; the R script performs the GET calculation."),indent=2))
    print(f"Prepared {len(rows)} cases for separate R GET execution")


if __name__=="__main__": main()
