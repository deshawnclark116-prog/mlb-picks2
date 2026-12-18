import unittest
from copy import deepcopy
from cbb_dynamic_player_matchup import forecast,side_vectors
def receipt(gid,seen,tip,graded=None,score=(80,70)):
    s=[105,105,0,0,0,0,6,0,[["123.0",100,.2,15]]]
    a=[105,105,0,0,0,0,6,0,[["456.0",100,.2,14]]]
    return dict(id=gid,seen=seen,tip=tip,g=[graded,*score,"GRADED"] if graded else None,h="1",a="2",home="H",away="A",hs=s,as_=a,neutral=False,pace=68,p=.60)
class Tests(unittest.TestCase):
    def test_later_grade_invisible(self):
        a=receipt("1","2026-12-01T00:00:00Z","2026-12-01T01:00:00Z","2026-12-02T00:00:00Z")
        b=receipt("2","2026-12-01T03:00:00Z","2026-12-02T01:00:00Z")
        b["as"]=b.pop("as_");a["as"]=a.pop("as_")
        original=forecast([a,b])["2"];a["g"][1:3]=[10,120]
        self.assertEqual(original,forecast([a,b])["2"])
        self.assertEqual(original["n_train"],0)
    def test_grade_strictly_before_receipt(self):
        a=receipt("1","2026-12-01T00:00:00Z","2026-12-01T01:00:00Z","2026-12-02T00:00:00Z")
        b=receipt("2","2026-12-02T00:00:00Z","2026-12-03T01:00:00Z")
        for r in (a,b):r["as"]=r.pop("as_")
        self.assertEqual(forecast([a,b])["2"]["n_train"],0)
        b["seen"]="2026-12-02T00:00:01Z"
        self.assertEqual(forecast([a,b])["2"]["n_train"],1)
    def test_attack_defense_role_keys(self):
        r=receipt("1","2026-12-01T00:00:00Z","2026-12-01T01:00:00Z");r["as"]=r.pop("as_")
        b,x=side_vectors(r,True,"dynamic_rotation")
        self.assertIn("attack:123",x);self.assertIn("allow:456",x)
        self.assertNotIn("attack:456",x)
if __name__=="__main__":unittest.main()
