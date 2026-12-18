import unittest
from datetime import date
import numpy as np
from cbb_tactical_adaptation_research import CENTER,SCALE,response,build
class TestTactical(unittest.TestCase):
 def test_similar_opponents(self):
    low=CENTER.copy();high=CENTER+3*SCALE
    h=[dict(opp_style=low,residual=10,style=low) for _ in range(5)]+[dict(opp_style=high,residual=-10,style=high) for _ in range(5)]
    self.assertGreater(response(h,low)[0],0);self.assertLess(response(h,high)[0],0)
 def test_constant_history(self):
    h=[dict(opp_style=CENTER,residual=5,style=CENTER) for _ in range(8)]
    np.testing.assert_allclose(response(h,CENTER),0,atol=1e-9)
 def test_target_and_previous_day_invisible(self):
    gs=[dict(id=str(d),day=date(2026,12,d),season=2027,h="1",a="2",neutral=False,margin=5,h_style=CENTER.copy(),a_style=CENTER.copy()) for d in range(1,11)]
    rows,_=build(gs);old=next(v for v in rows if v["id"]=="9")
    gs[7]["margin"]=55;gs[7]["h_style"]=CENTER+5*SCALE
    gs[8]["margin"]=-20;gs[8]["a_style"]=CENTER-3*SCALE
    rows,_=build(gs);new=next(v for v in rows if v["id"]=="9")
    for k in ("base","style","adaptation"):self.assertEqual(old[k],new[k])
    self.assertNotEqual(old["y"],new["y"])
if __name__=="__main__":unittest.main()
