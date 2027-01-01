# Data inputs and provenance

The neuronal analysis uses a processed subset of the Allen Brain Cell Atlas MERFISH data. This directory contains the neuron table used for the pair screen, tables for the observation-window comparison, and inputs for numerical verification.

| File | Contents | Rows | SHA-256 |
| --- | --- | ---: | --- |
| `medullary_neurons_with_cluster_labels.csv` | Cell IDs, section labels, registered CCF coordinates, and the study's cluster labels at k = 50, 125, and 145 | 12,770 | `b268c002118effca1557ce04620dc13c4b6243304768bd5a708fb30c164fe2c2` |

The pair screen reads `cell_label`, `x_ccf`, `y_ccf`, `z_ccf`, and `cluster_id_k=145` from `medullary_neurons_with_cluster_labels.csv`. The CCF coordinates are in millimetres. The cluster labels were assigned in the preceding gene-expression analysis and are treated as fixed here; gene-expression clustering is not rerun in this repository.

`prior_window_comparison/` contains four tables from the observation-window analysis. They are inputs to the window-sensitivity plot, not outputs of a new screen in this repository:

| File | Contents |
| --- | --- |
| `window_sensitivity.csv` | Pair 3–127 results across cuboid protocols with 999 shifts |
| `cluster_3_vs_127_9999_windows.csv` | Pair 3–127 results across cuboids with 9,999 shifts |
| `real_pairs_9999_sample_box.csv` | Selected cluster-pair results in the shared sample cuboid with 9,999 shifts |
| `real_pairs_window_reassessment.csv` | Summary of selected pairs across the compared cuboids |

`validation_inputs/` contains 14 neuronal curve ensembles, one constructed ERL tie example, and a 10,440-pair inference table. The independent R `GET` check uses these inputs to compare ERL calculations and BH/BY adjustment. The inference table is a verification input; it is not an additional neuronal screen.

The Allen-derived MERFISH data and registered coordinates come from the [Allen MERFISH dataset](https://alleninstitute.github.io/abc_atlas_access/descriptions/MERFISH-C57BL6J-638850.html) and its [CCF mapping](https://alleninstitute.github.io/abc_atlas_access/descriptions/MERFISH-C57BL6J-638850-CCF.html). 

File hashes are recorded in [SHA256SUMS.txt](SHA256SUMS.txt). From `data/`, verify them with `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` where GNU coreutils is available.
