import sys
from pathlib import Path
import unittest
import itertools
import numpy as np
from scipy.stats import false_discovery_control
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brainstem_patterns.spatial_summaries import *


class SpatialSummariesTests(unittest.TestCase):
    def test_bh_hand(self):
        q,reject,k=adjust_pvalues([.001,.01,.03,.04,.2])
        np.testing.assert_allclose(q,[.005,.025,.05,.05,.2],atol=1e-15)
        self.assertEqual(k,4);self.assertEqual(reject.sum(),4)

    def test_bh_ties_mapping(self):
        p=np.array([1,.01,.03,.01]);q,_,_=adjust_pvalues(p)
        np.testing.assert_allclose(q,[1,.02,.04,.02])
        order=np.array([3,1,0,2]);np.testing.assert_array_equal(adjust_pvalues(p[order])[0],q[order])

    def test_bh_by_library_cases(self):
        rng=np.random.default_rng(9001)
        cases=[np.zeros(10),np.ones(10),np.array([.05]),np.array([0.,1.])]
        cases += [rng.random(n) for n in (2,5,100,10440)]
        cases += [rng.integers(0,10,n)/10 for n in (10,100,1000)]
        for p in cases:
            for method in ("bh","by"):
                q,r,k=adjust_pvalues(p,method)
                np.testing.assert_allclose(q,false_discovery_control(p,method=method),rtol=1e-12,atol=1e-14)
                np.testing.assert_array_equal(q<=.05,r)

    def test_invalid_p(self):
        for p in ([np.nan],[np.inf],[-.1],[1.1],[[.1]]):
            with self.assertRaises(ValueError): adjust_pvalues(p)
        self.assertEqual(len(adjust_pvalues([])[0]),0)

    def test_pair_count(self):
        pairs=list(itertools.combinations(range(145),2))
        self.assertEqual(len(pairs),10440);self.assertEqual(len(set(pairs)),10440)

    def test_radius_indices(self):
        x=np.r_[np.full(10,-1.),np.full(10,3.)]
        s=radius_summary(x,np.arange(1,21))
        self.assertEqual(s["mean_small"],-1);self.assertEqual(s["mean_large"],3);self.assertEqual(s["mean_full"],1)
        self.assertEqual(s["transition"],"negative_to_positive")
        self.assertEqual(s["first_crossing_radius"],10.25)

    def test_crossings_and_zeros(self):
        r=np.arange(1,21)
        self.assertEqual(radius_summary(np.ones(20),r)["crossing_count"],0)
        self.assertEqual(radius_summary(np.zeros(20),r)["transition"],"near_zero_to_near_zero")
        x=np.r_[-np.ones(5),np.zeros(5),np.ones(10)]
        self.assertEqual(radius_summary(x,r)["crossing_count"],1)
        self.assertEqual(radius_summary(x,r)["first_crossing_radius"],8)
        self.assertEqual(radius_summary(np.tile([-1.,1.],10),r)["crossing_count"],19)
        x=np.r_[np.ones(5),np.zeros(5),np.ones(10)]
        self.assertEqual(radius_summary(x,r)["crossing_count"],0)

    def test_proximity_reference_and_containment(self):
        a=np.array([[0.,0,0]]);b=np.array([[0.,0,0],[2.,0,0]])
        d=directional_coverage(a,b,[.1])
        self.assertEqual(d["proximity_A_to_B_r0"],1)
        self.assertEqual(d["proximity_B_to_A_r0"],.5)
        self.assertEqual(d["median_A_to_B"],np.median(cdist(a,b).min(axis=1)))
        rev=directional_coverage(b,a,[.1])
        self.assertEqual(d["proximity_A_to_B_r0"],rev["proximity_B_to_A_r0"])

    def test_corrected_band_includes_accepted(self):
        lo,hi=corrected_saved_envelope(np.array([0.,3]),np.array([1.,1]),np.array([2.,2]),.06)
        np.testing.assert_array_equal(lo,[0,1]);np.testing.assert_array_equal(hi,[2,3])
        lo,hi=corrected_saved_envelope(np.array([0.]),np.array([1.]),np.array([2.]),.05)
        self.assertEqual(lo[0],1)


if __name__=="__main__": unittest.main()
