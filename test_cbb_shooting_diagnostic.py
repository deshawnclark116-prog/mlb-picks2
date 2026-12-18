import unittest
from datetime import date
import numpy as np
from cbb_shooting_diagnostic import split,efg,build,expected
class Tests(unittest.TestCase):
 def test_exact_split(self):
    a=np.array([.58,.33,.42]);b=np.array([.45,.41,.3])
    self.assertAlmostEqual(split(a,b).sum(),efg(a)-efg(b))
    np.testing.assert_allclose(split(a,b),-split(b,a))
 def test_defensive_sign(self):
    off=np.array([.5,.35,.4]);def_weak=np.array([.65,.4,.4]);def_good=np.array([.4,.25,.4])
    a=expected((off,def_good),(off,def_weak),True)
    self.assertLess(a["subtract_proxy"][0],0);self.assertGreater(a["aggregate"][1],0);self.assertGreater(a["raw_split"][0],0)
 def test_no_target_or_previous_day(self):
    games=[dict(id=str(d),season=2027,day=date(2026,12,d),h="1",a="2",neutral=False,hs=80,as_=60,hc=np.array([40,20,20,8]),ac=np.array([40,18,20,7])) for d in range(1,11)]
    a,_=build(games);v=next(x for x in a if x["id"]=="9")
    games[7]["hc"]=np.array([40,40,20,20]);games[8]["hc"]=np.array([40,39,20,18])
    b,_=build(games);w=next(x for x in b if x["id"]=="9")
    for k in v["features"]:np.testing.assert_allclose(v["features"][k],w["features"][k])
    self.assertNotEqual(v["actual"],w["actual"])
