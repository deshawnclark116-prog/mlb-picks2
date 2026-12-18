import unittest
from datetime import date
import numpy as np
from cbb_rotation_shock_research import core_features,build
def box(ids=("a","b","c","d","e"),pts=10):return {p:(40,pts) for p in ids}
class TestShock(unittest.TestCase):
    def test_actual_participation_only(self):
        hist=[box() for _ in range(6)]
        f=core_features(hist,{"b","c","d","e","f"})
        self.assertEqual(f[2],.2);self.assertEqual(f[3],.5)
        self.assertEqual(core_features(hist,None)[2],0)
        self.assertTrue(np.array_equal(f[:2],core_features(hist,None)[:2]))
    def test_stale_absence_not_novel(self):
        hist=[box(("b","c","d","e","f")) for _ in range(3)]+[box() for _ in range(3)]
        self.assertEqual(core_features(hist,{"b","c","d","e","f"})[2],0)
        self.assertEqual(core_features(hist,{"a","b","c","d","e"})[4],.2)
    def test_missing_box(self):self.assertIsNone(core_features([box()]*5+[{}],set("abcde")))
    def test_cutoff(self):
        gs=[];bs={}
        for d in range(1,11):
            g=dict(id=str(d),day=date(2026,12,d),h="1",a="2",season=2027,margin=5,neutral=False);gs.append(g)
            bs[(str(d),"1")]=box();bs[(str(d),"2")]=box()
        # On day 9, day 8 is not available; change day 8 should not change day 9 features.
        r,_=build(gs,bs);a=next(q for q in r if q["id"]=="9")
        bs[("8","1")]=box(("x","y","z","v","w"));r,_=build(gs,bs);b=next(q for q in r if q["id"]=="9")
        self.assertEqual(a,b)
if __name__=="__main__":unittest.main()
