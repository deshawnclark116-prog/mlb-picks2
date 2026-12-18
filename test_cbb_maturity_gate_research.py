import unittest
from cbb_maturity_gate_research import candidates
class TestGate(unittest.TestCase):
    def setUp(self):
        self.r=dict(p=.60,hs=[0]*6+[6],**{"as":[0]*6+[7]},neutral=False,sd=13)
        self.s=dict(schedule_adjusted=.43,adjusted_margin=-2,raw_margin=3)
        self.d=dict(dynamic_rotation=.45)
    def test_protect(self):
        for p in (.8,.91,.15):
            self.r["p"]=p;z=candidates(self.r,self.s,self.d,[3,3])
            self.assertEqual(z["mature_schedule"],p);self.assertEqual(z["marginal_schedule"],p)
    def test_maturity_neutral(self):
        self.r["hs"][6]=4
        self.assertEqual(candidates(self.r,self.s,self.d,[3,3])["mature_schedule"],.6)
        self.r["hs"][6]=6;self.r["neutral"]=True
        self.assertEqual(candidates(self.r,self.s,self.d,[3,3])["mature_schedule"],.6)
    def test_evidence(self):
        z=candidates(self.r,self.s,self.d,[0,3]);self.assertEqual(z["graph_weighted"],.6);self.assertEqual(z["marginal_schedule"],.6);self.assertEqual(z["mature_consensus"],.6)
        self.assertEqual(candidates(self.r,self.s,self.d,[3,3])["mature_schedule"],.43)
if __name__=="__main__":unittest.main()
