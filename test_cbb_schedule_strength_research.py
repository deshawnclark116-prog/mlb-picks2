import unittest
from cbb_schedule_strength_research import net,forecast
def receipt(gid,seen,tip,grade=None,score=(80,70),neutral=False):
    return dict(id=gid,seen=seen,tip=tip,g=[grade,*score,"GRADED"] if grade else None,h="1",a="2",hs=[110,112],**{"as":[108,100]},neutral=neutral,pace=68,p=.6)
class TestSchedule(unittest.TestCase):
    def test_net_uses_own_allowance(self):
        r=receipt("1","2026-12-01T00:00:00Z","2026-12-02T00:00:00Z")
        self.assertEqual(net(r,True),10);self.assertEqual(net(r,False),-4)
    def test_later_grade_invisible(self):
        a=receipt("1","2026-12-01T00:00:00Z","2026-12-01T01:00:00Z","2026-12-02T00:00:00Z")
        b=receipt("2","2026-12-02T00:00:00Z","2026-12-03T00:00:00Z")
        x=forecast([a,b])["2"];a["g"][1:3]=[12,100]
        self.assertEqual(x,forecast([a,b])["2"]);self.assertEqual(x["n_train"],0)
        b["seen"]="2026-12-02T00:00:01Z";self.assertEqual(forecast([a,b])["2"]["n_train"],1)
    def test_neutral_symmetry(self):
        a=receipt("1","2026-12-01T00:00:00Z","2026-12-02T00:00:00Z",neutral=True)
        b=dict(a,id="2",h=a["a"],a=a["h"],hs=a["as"],**{"as":a["hs"]})
        p=forecast([a,b]);self.assertAlmostEqual(p["1"]["schedule_adjusted"]+p["2"]["schedule_adjusted"],1)
if __name__=="__main__":unittest.main()
