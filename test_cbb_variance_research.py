import unittest,numpy as np
from cbb_variance_research import fit_variance,predict_sd
class Variance(unittest.TestCase):
    def test_scale(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(2000,2));r=rng.normal(size=2000)*np.exp(2+.25*x[:,0])
        f=fit_variance(x,r)
        self.assertGreater(predict_sd([2,0],f),predict_sd([-2,0],f))
