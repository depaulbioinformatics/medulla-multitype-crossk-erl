# Analysis commands

Run stages from the repository root with `.venv/bin/python run.py <stage>`. The [main README](../README.md) gives the setup and recommended order. Scripts locate `data/` and `results/` within this repository.

| Stage | Main calculation | Output |
| --- | --- | --- |
| `check` | Unit tests and numerical audits of the included results | Test output and reports in `results/audits/` |
| `controlled` | Twelve seed-42 patterns, cross-\(K\), 999 shifts and 999 label randomizations | `results/controlled/single_realization/` |
| `repeated` | 200 independent patterns for each of three generators, 199 randomizations per model | `results/controlled/repeated_realizations/` |
| `robustness` | Additional generator seeds 43–45 | `results/controlled/sensitivity/` |
| `neuronal` | 10,440 cluster pairs, 999 shifts each, conservative ERL and BH/BY, adjacent-radius terms | `results/neuronal/` |
| `calibration` | Four uniform-point population sizes, 200 realizations each | `results/calibration/` |
| `figures` | PNGs from numerical results | `results/figures/manuscript/` and `results/figures/supplementary/` |

`run.py full` executes `controlled`, `repeated`, `robustness`, `neuronal`, `calibration`, `figures`, and `check` in that order. The stage definitions in [`run.py`](../run.py) show the exact scripts and arguments.

The four multilobe controlled cases use seed 42 for focal coordinates and seed 43 for target coordinates. This seed-43 use is separate from the extra generator seeds in `robustness`.

The neuronal screen writes per-pair curves under `results/neuronal/pair_screen/`. `summarize_pairwise_inference.py` reads the screen outputs to calculate conservative p-values and BH/BY selections. `analyze_neuronal_increments.py` calculates adjacent-radius terms for the selected pairs. The `neuronal` stage runs these scripts in order and is computationally expensive.

For a one-pair example, run `.venv/bin/python analysis/scripts/screen_neuronal_cluster_pairs.py example --pair 3 15 --shifts 9` from the repository root. Its outputs go to `results/neuronal/examples/pair_screen/` and do not enter the full-screen BH/BY calculation.

The selected 9,999-shift sensitivity analysis is separate from the 10,440-pair screen. Run `.venv/bin/python analysis/scripts/selected_9999_shift_sensitivity.py --pair 3 127` for one selected pair, or use `--all-selected` for the 541-pair subset. The [results guide](../results/README.md#selected-9999-shift-subset) explains the selection and included records.

The optional R `GET` scripts compare ERL calculations on 15 included curve ensembles. They are independent of the main Python analysis. From `analysis/`, install `GET` into the local `.r-library/` if needed, then run:

```sh
Rscript --vanilla scripts/install_r_get.R
../.venv/bin/python scripts/prepare_r_get_inputs.py
../.venv/bin/python scripts/prepare_r_get_binary_inputs.py
Rscript --vanilla scripts/run_r_get_verification.R
Rscript --vanilla scripts/run_r_get_verification.R --binary
../.venv/bin/python scripts/verify_r_get_results.py
```

The figure stage writes PNGs to `results/figures/` and numerical panel inputs to `results/figures/data/` or `results/figures/panels/`. The seven [notebooks](../notebooks/README.md) save their own plots under `results/figures/notebooks/`. 
