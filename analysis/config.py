"""Shared input and result paths for the neuronal analyses."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data"
RESULT_DIR = ROOT.parent / "results"
PAIR_SCREEN_DIR = RESULT_DIR / "neuronal/pair_screen"
PRIOR_WINDOW_DIR = DATA_DIR / "prior_window_comparison"

CLUSTER_CSV = DATA_DIR / "medullary_neurons_with_cluster_labels.csv"
