# Medullary multitype cross-K and ERL

Analysis code, selected inputs, and numerical results for *Multiscale Analysis of Multitype Point Pattern in Brainstem Spatial Transcriptomics*. The project evaluates three-dimensional medullary MERFISH neuron coordinates with edge-corrected cross-\(K\) curves and extreme rank length (ERL) whole-curve tests. Controlled point patterns compare toroidal shifts with random labeling.

Scripts and notebooks use paths within this repository. The neuronal analysis starts from a processed table of soma coordinates and fixed cluster labels; it does not repeat gene-expression clustering.



## Start here

Use Python 3.9 or a newer version supported by the packages in `requirements.txt`. The code was checked locally with Python 3.9.16. The saved seed-42 coordinates were produced with NumPy 1.24.3, so exact coordinate matches are not guaranteed with other NumPy versions.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py check
.venv/bin/python run.py figures
```

`check` runs unit tests and numerical audits of the included results. `figures` renders plots from numerical data into `results/figures/manuscript/` and `results/figures/supplementary/`. The notebooks render their own plots cell by cell.

To work through the analysis interactively, start `.venv/bin/jupyter lab` from the repository root and open the [notebook guide](notebooks/README.md). The R `GET` comparison is optional and has separate instructions in the [analysis guide](analysis/README.md).

`run.py` calls the scripts listed in its `STAGES` table. Calculation stages write numerical results under `results/`; the figure stage reads those results and writes PNGs. Figure provenance JSON files record the numerical inputs and their hashes. Individual scripts can also be run from the repository root.

The [notebooks](notebooks/README.md) follow the paper's analysis order. They render plots inline and save PNGs under `results/figures/notebooks/`. Full recalculations are off by default; the notebook guide describes every `RUN_*` switch.

To inspect the neuronal test without running the full screen, use `.venv/bin/python analysis/scripts/screen_neuronal_cluster_pairs.py example --pair 3 15 --shifts 9`. Its files go to `results/neuronal/examples/pair_screen/`; the example does not replace the reported 999-shift screen.

## Full analyses

Run these stages from the repository root when a complete recomputation is needed:

```sh
.venv/bin/python run.py controlled
.venv/bin/python run.py repeated
.venv/bin/python run.py robustness
.venv/bin/python run.py neuronal
.venv/bin/python run.py calibration
.venv/bin/python run.py figures
```

For one complete run in that order, followed by the numerical checks, use `.venv/bin/python run.py full`. This includes the 10,440-pair neuronal screen and can take a long time. `run.py figures` alone renders from the numerical results already present.

`controlled` generates the 12 seed-42 configurations with 999 randomizations per reference model. Eight configurations appear in the main Figure 3, and the other four are rendered as a separate supplementary panel. In the four multilobe configurations, seed 42 generates the focal population and seed 43 generates the target population. `repeated` generates 200 patterns for each of three configurations, with 199 randomizations per model. `robustness` runs the additional controlled seeds 43–45 described in the paper. These generator seeds are distinct from the multilobe target seed.

`neuronal` reruns all 10,440 pair tests with 999 shifts per pair, then computes conservative ERL p-values, BH/BY selections, and adjacent-radius components. `calibration` reruns the separate uniform-point experiment. The 9,999-shift sensitivity analysis covers a selected subset, not the full pair family; run `.venv/bin/python analysis/scripts/selected_9999_shift_sensitivity.py --pair 3 127` to recalculate one selected pair. The repository includes the numerical summaries needed for its figures, but not all 999 randomized curves for every neuronal pair.

## Project map

| Path | Contents |
| --- | --- |
| [`analysis/brainstem_patterns/`](analysis/brainstem_patterns/) | Point-pattern generators, estimators, shifts, labeling, ERL, and data loading |
| [`analysis/brainstem_patterns/toys.py`](analysis/brainstem_patterns/toys.py) | Generates the controlled synthetic three-dimensional two-population patterns used to compare reference models; “toy” refers to these constructed examples, not the MERFISH neuron data |
| [`analysis/scripts/`](analysis/scripts/) | Analysis stages, numerical audits, and PNG renderers |
| [`analysis/tests/`](analysis/tests/) | Small, hand-checkable estimator and reference-model tests |
| [`notebooks/`](notebooks/README.md) | Seven standalone notebooks in analysis order |
| [`data/`](data/) | Processed 12,770-neuron input, prior window comparison, and verification inputs |
| [`results/`](results/) | Saved controlled, neuronal, calibration, and equation-check results |
| `results/figures/manuscript/` | PNGs rendered by `run.py figures` |
| `results/figures/notebooks/` | Notebook PNGs organized by analysis step |
| `results/figures/supplementary/` | Four additional seed-42 controlled configurations, generated on demand |
| [`results/neuronal/sensitivity/`](results/README.md#selected-9999-shift-subset) | Earlier selected 9,999-shift records and five full curve ensembles |



The optional R `GET` comparison is a verification of ERL calculations, separate from the Python analysis. Results for 15 checked curve ensembles are in [`results/verification/r_get/binary_exact/R_GET_execution_results.csv`](results/verification/r_get/binary_exact/R_GET_execution_results.csv). The R scripts and verification commands are described in [analysis/README.md](analysis/README.md).

## Figure sources

| Manuscript graphic | Numerical source or renderer |
| --- | --- |
| Figure 3, controlled configurations | `render_manuscript_panels.py`; saved seed-42 coordinates |
| Figure 4, reference envelopes | `render_reference_model_global_envelopes.py`; saved randomized curves |
| Figure 5, adjacent-radius terms | `render_manuscript_panels.py`; saved pair 103→137 components |
| Figure 6, BH/BY thresholds | `render_screen_thresholds.py`; saved 10,440-pair table |
| Figure 7, observed pairs | `render_observed_pair_interpretation.py`; soma coordinates and cross-\(K\) curves |
| Figure 8, uniform calibration | `render_manuscript_panels.py`; saved 200-run summary |
| Supplementary Figure S1, four additional configurations | `render_manuscript_panels.py` and notebook 1; saved seed-42 coordinates |

The renderers check their numerical inputs. Layouts can vary slightly with plotting-library versions, especially three-dimensional camera views. Generate the PNGs with `run.py figures` or follow the notebook cells for the underlying analysis.
