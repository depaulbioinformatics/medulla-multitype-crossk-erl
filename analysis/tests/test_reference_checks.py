"""Check ERL tie handling and cross-K arithmetic with constructed examples."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from brainstem_patterns.reference_checks import reference_erl, explicit_cross_k, counterexample_curves


class AuditReferenceTests(unittest.TestCase):
    def test_complete_tie(self):
        ref = reference_erl(np.ones((4, 3)))
        np.testing.assert_array_equal(ref["scores"], np.full(4, .625))
        np.testing.assert_array_equal(ref["upper"], np.ones(4))
        np.testing.assert_array_equal(ref["lower"], np.zeros(4))

    def test_exact_conditional_anti_conservatism(self):
        ref = reference_erl(counterexample_curves())
        self.assertEqual(np.sum(ref["scores"] <= .05), 8)
        self.assertEqual(np.sum(ref["upper"] <= .05), 0)
        self.assertEqual(ref["scores"][0], .045)
        self.assertEqual(ref["upper"][0], .08)

    def test_including_accepted_observation(self):
        ref = reference_erl(np.arange(20.)[:, None])
        self.assertEqual(ref["scores"][0], .075)
        self.assertEqual(ref["lo"][0], 0)
        self.assertEqual(ref["hi"][0], 19)

    def test_permutation_and_common_centering(self):
        curves = np.random.default_rng(9).normal(size=(100, 20))
        ref = reference_erl(curves)
        permutation = np.random.default_rng(10).permutation(100)
        np.testing.assert_array_equal(reference_erl(curves[permutation])["scores"], ref["scores"][permutation])
        np.testing.assert_array_equal(reference_erl(curves - np.arange(20))["scores"], ref["scores"])

    def test_bad_inputs(self):
        for values in (np.ones(4), np.ones((1, 2)), np.full((4, 2), np.nan)):
            with self.assertRaises(ValueError):
                reference_erl(values)

    def test_literal_sum(self):
        a, b = np.array([[0., 0, 0]]), np.array([[1., 0, 0], [2., 0, 0]])
        result = explicit_cross_k(a, b, [.5, 1., 2.], 10., np.array([[1.], [.5], [.25]]))
        np.testing.assert_array_equal(result, [0., 10., 40.])


if __name__ == "__main__":
    unittest.main()
