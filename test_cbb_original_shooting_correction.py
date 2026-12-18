import unittest
import numpy as np
from cbb_original_shooting_correction import corrected_vector,transfer,report
class Test(unittest.TestCase):
 def test_sign(self):
    h={"efg":.5,"efg_allowed":.4};a={"efg":.5,"efg_allowed":.6};v=np.arange(22,dtype=float)
    z=corrected_vector(v,h,a)
    self.assertGreater(z[8],z[9]);np.testing.assert_equal(v[10:],z[10:])
 def test_protect_and_bound(self):
    p=np.array([.81,.52,.60,.30]);m=np.array([12.,.5,3.,-5.]);sd=np.full(4,13.)
    q,n=transfer(p,m,sd,np.array([-100.,-100.,100.,100.]),np.array([True,True,False,True]))
    self.assertEqual(q[0],p[0]);self.assertEqual(q[2],p[2]);self.assertAlmostEqual(n[1],-5.5);self.assertAlmostEqual(n[3],1.)
 def test_paired_count(self):
    p=np.array([.55,.55,.55,.55]);q=np.array([.4,.4,.55,.55]);y=np.array([False,True,True,False])
    s=report(p,q,y,np.zeros(4),np.ones(4))["competitive"]
    self.assertEqual(s["fixed_misses"],1);self.assertEqual(s["broken_wins"],1);self.assertEqual(s["original_wins"],s["corrected_wins"])
