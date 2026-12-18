import copy, unittest
from cbb_competitive_research import features, selective_graph_probability, load, metrics
from cbb_player_graph_research import rotation, inputs, fit
from datetime import date,timedelta
import numpy as np

def r(gid,seen,tip,g=None,h="H",a="A"):
    return dict(id=gid,sha=gid,h=h,a=a,home=h,away=a,seen=seen,tip=tip,version="CBB_HYBRID_V1",
        neutral=False,p=.62,m=4.,sd=13.,pace=70.,hpace=70.,apace=70.,
        hs=[108,106,1,0,1,.01,10,2,[["p",100,.2,12]]],
        **{"as":[108,106,1,0,1,.01,10,2,[["q",100,.2,12]]]},g=g)
class Tests(unittest.TestCase):
    def test_future_grade_invariance(self):
        old=r("1","2026-12-01T10:00:00+00:00","2026-12-01T20:00:00+00:00",["2026-12-03T10:00:00+00:00",100,60,"GRADED"])
        curr=r("2","2026-12-02T10:00:00+00:00","2026-12-02T20:00:00+00:00")
        f=features([old,curr])["2"]; old2=copy.deepcopy(old);old2["g"][1]=62
        ff=features([old2,curr])["2"];self.assertEqual(f["res"],ff["res"]);self.assertEqual(f["res"],0)
        old["g"][0]="2026-12-02T09:00:00+00:00"
        self.assertGreater(features([old,curr])["2"]["res"],0)
    def test_no_high_confidence_replacement(self):
        row=r("1","2026-12-01T10:00:00+00:00","2026-12-01T20:00:00+00:00")
        row["p"]=.91; self.assertIsNone(selective_graph_probability(row,{"res":100}))
        row["p"]=.62; self.assertGreater(selective_graph_probability(row,{"res":15}),.8)
    def test_road_winners_graded_correctly(self):
        self.assertEqual(metrics([.2,.8],[False,True])["wins"],2)
    def test_roster_share_and_unknown_player(self):
        rot=rotation([{"p":40,"q":20},{"p":20,"r":40}])
        self.assertAlmostEqual(sum(rot.values()),1)
        row=dict(h="H",a="A",hp={"p":1.},ap={"q":1.},neutral=False,margin=5.,day=date(2026,1,1))
        X,index=inputs([row],"players")
        self.assertEqual(X[0,index["p:p"]],5)
        self.assertEqual(X[0,index["p:q"]],-5)
        unseen=dict(row,hp={"unseen":1.})
        X2,_=inputs([unseen],"players",index)
        self.assertEqual(X2[0,index["p:p"]],0)
        self.assertNotIn("p:unseen",index)
        coef,index=fit([row],"teams_players",row["day"]+timedelta(days=7))
        self.assertTrue(np.isfinite(coef).all())
if __name__=="__main__":unittest.main()
