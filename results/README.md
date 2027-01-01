# Numerical results and figures

This directory contains the included numerical outputs used by the notebooks and figure scripts. Analysis stages can recalculate them in place. Intermediate per-pair shift curves and checkpoints from a full neuronal rerun are ignored by Git.

| Folder | Contents |
| --- | --- |
| `controlled/single_realization/` | Twelve seed-42 configurations and both 999-randomization reference-model tests |
| `controlled/repeated_realizations/` | Three generators, 200 realizations each, with decision counts and Wilson intervals |
| `controlled/sensitivity/` | Controlled checks at generator seeds 43–45 |
| `neuronal/inference/` | Conservative pairwise p-values, BH/BY summaries, and observed curve array |
| `neuronal/curve_components/` | Adjacent-radius terms for the 242 BH-selected pairs |
| `neuronal/sensitivity/` | Historical selected 9,999-shift records and five complete ensembles |
| `calibration/uniform_construction/` | Separate uniform-construction rejection counts |
| `verification/curve_components/` | Controlled 228-increment calculation |
| `verification/r_get/` | R `GET` comparison for 15 selected curve ensembles |
| `figures/data/` and `figures/panels/` | Numerical inputs produced or read by figure renderers |
| `figures/manuscript/` | Figure 3–8 PNGs and available provenance records |
| `figures/notebooks/` | Notebook PNGs grouped by analysis step |
| `figures/supplementary/` | Four additional controlled configurations; generated on demand |

The included 10,440-pair table records the 999-shift neuronal screen. The repository includes its pairwise inference table and curve summaries, but not every randomized curve for every pair. `.venv/bin/python run.py neuronal` regenerates the full screen; `.venv/bin/python run.py figures` renders from numerical results already present. 

## Selected 9,999-shift subset

`neuronal/sensitivity/selected_9999_historical.csv` records 541 selected pairs. The recorded reasons include near-threshold cases, negative-curve cases, previously examined pairs, and controls. This is neither a random sample nor a complete screen; its p-values cannot replace the 10,440-pair table for BH/BY adjustment. 

The table contains historical 999- and 9,999-shift midpoint scores and conservative upper p-values for the 9,999-shift tests. The full 999-shift screen's conservative p-values are in `neuronal/inference/pairwise/all_pairs_inference_v2_M999.csv`. Five complete 9,999-shift ensembles are included under `neuronal/sensitivity/five_reference_ensembles/`; notebook 6 re-ranks these 10,000-curve sets. The other 536 complete ensembles are not included.

To recompute one selected pair, run `.venv/bin/python analysis/scripts/selected_9999_shift_sensitivity.py --pair 3 127` from the repository root. Use `--all-selected` for all 541 pairs. Outputs go to the Git-ignored `neuronal/sensitivity/recomputed_9999/` directory and do not alter the full-screen BH selections.

## Figures

`figures/manuscript/` contains the six result plots numbered Figure 3–8. Run `.venv/bin/python run.py figures` to render the result plots and the four additional controlled configurations in `figures/supplementary/`. 

The notebooks write their own plots under `figures/notebooks/`. Notebook 5 generates 16 contact sheets for the 242 BH-selected pairs under `figures/notebooks/neuronal_pair_atlas/contact_sheets/`; each sheet holds up to 16 pairs. Blue points show focal cluster A, orange points show target cluster B, and each panel labels both cluster IDs and soma counts. The registered CCF coordinates are in millimetres. The panels share a viewing angle but use pair-specific cubic axis ranges, so printed panel sizes are not a common spatial scale. 
