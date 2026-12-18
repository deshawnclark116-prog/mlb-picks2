import unittest
from datetime import date
import numpy as np
from cbb_shot_volume_diagnostic import observation,build,evaluate
class Test(unittest.TestCase):
 def box(self,tpa=20):
    return dict(fga=60,tpa=tpa,tpm=7,fta=20,to=12,**{"or":10})
 def test_factor_identity(self):
    b,o=self.box(),self.box(28)
    self.assertAlmostEqual(np.prod(observation(b,o)[:3]),20)
    self.assertAlmostEqual(np.prod(observation(o,b)[:3]),28)
 def test_no_target_or_previous_day_leakage(self):
    g=[dict(id=str(i),season=2027,day=date(2026,12,i),h="h",a="a",hs=80,as_=70,hb=self.box(),ab=self.box(28),neutral=False) for i in range(1,11)]
    r,_=build(g);old=next(x for x in r if x["id"]=="9")
    g[7]["hb"]=self.box(35);g[8]["hb"]=self.box(36)
    r,_=build(g);new=next(x for x in r if x["id"]=="9")
    for k in ("offense","matchup","adapt","factor","pct","recent3","recent10"):np.testing.assert_allclose(old["sides"][0][k],new["sides"][0][k])
    self.assertNotEqual(old["sides"][0]["actual_3pa"],new["sides"][0]["actual_3pa"])
 def test_eval_json(self):
    import json
    g=[dict(id=f"{s}-{i}",season=s,day=date(s-1,12,i),h="h",a="a",hs=80,as_=70,hb=self.box(18+i),ab=self.box(28),neutral=False) for s in (2025,2026,2027) for i in range(1,11)]
    r,_=build(g)
    out=evaluate(r,[dict(x,p=.65,archive_pace=70) for x in r if x["season"]==2027 or False])
    json.dumps(out,allow_nan=False)
    self.assertGreater(out["exact_competitive"]["games"],0)
