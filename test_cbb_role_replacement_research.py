import unittest,numpy as np
from cbb_role_replacement_research import correction
def box():return {p:(40,20 if p=="star" else 5,6 if p=="star" else 1,5,2,4) for p in ("star","b","c","d","e")}
class TestReplacement(unittest.TestCase):
 def test_star_replacement(self):
    h=[box() for _ in range(6)]
    b,d,changed=correction(h,{"b","c","d","e"})
    self.assertTrue(changed);self.assertLess(d[0],0);self.assertLess(d[1],0)
 def test_equal_roles_no_change(self):
    h=[{p:(40,10,3,5,2,4) for p in ("a","b","c","d","e")} for _ in range(6)]
    b,d,changed=correction(h,{"b","c","d","e"})
    self.assertTrue(changed);np.testing.assert_allclose(d,0,atol=1e-9)
 def test_no_change(self):
    h=[box() for _ in range(6)]
    b,d,changed=correction(h,set(h[0]))
    self.assertFalse(changed);np.testing.assert_allclose(d,0,atol=1e-9)
if __name__=="__main__":unittest.main()
