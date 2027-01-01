"""Check that pair-screen output has the fields required for inference."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))
from scripts import summarize_pairwise_inference as summary  # noqa: E402


class ScreenSummaryHandoff(unittest.TestCase):
    def test_rebuild_reads_screen_radius_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "curves").mkdir()
            (root / "envelopes").mkdir()
            radii = np.linspace(.1, 2.0, 20)
            observed = np.arange(20, dtype=float)
            stem = "pair_3_15_M999.npz"
            np.savez(root / "curves" / stem, distances=radii,
                     observed=observed, centred=observed - 1)
            np.savez(root / "envelopes" / stem, distances=radii,
                     lower=observed - 2, upper=observed + 2)
            table = pd.DataFrame([dict(cluster_A=3, cluster_B=15, erl_p_upper=.06)])
            original = summary.SCREEN
            try:
                summary.SCREEN = root
                summary.rebuild_curve_array(table, root)
            finally:
                summary.SCREEN = original
            with np.load(root / "arrays/all_pairs_curves_envelopes_v2_M999.npz") as result:
                np.testing.assert_array_equal(result["radii"], radii)
                np.testing.assert_array_equal(result["centered"][0], observed - 1)
                self.assertEqual(result["observed"].shape, (1, 20))


if __name__ == "__main__":
    unittest.main()
