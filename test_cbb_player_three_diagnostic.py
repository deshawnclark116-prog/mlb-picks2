import unittest
from datetime import date
import numpy as np
from cbb_player_three_diagnostic import valid_box,forecast,with_oracle,build
class Test(unittest.TestCase):
 def box(self,a=3,m=1):
    return {str(i):(20,a,m) for i in range(10)}
 def test_matches_team_attempts(self):
    self.assertTrue(valid_box(self.box(),[30,15,30,10]))
    self.assertIs(type(valid_box(self.box(),np.array([30,15,30,10]))),bool)
    self.assertFalse(valid_box(self.box(),[30,15,31,10]))
 def test_missing_is_not_absence(self):
    c=np.array([30,15,30,10]);hist=[(c,c,self.box())]*5
    self.assertIsNotNone(forecast(hist,{},2027))
    hist[-1]=(c,c,None);self.assertIsNone(forecast(hist,{},2027))
 def test_target_data_only_oracle(self):
    c=np.array([30,15,30,10]);g=[];boxes={}
    for i in range(1,11):
        g.append(dict(id=str(i),season=2027,day=date(2026,12,i),h="h",a="a",hc=c.copy(),ac=c.copy(),hs=80,as_=70,neutral=False))
        for side in ("h","a"):boxes[(str(i),side)]=self.box()
    r,_=build(g,boxes);before=next(x for x in r if x["id"]=="9")
    boxes[("9","h")]=self.box(4,1);g[8]["hc"][2]=40
    boxes[("8","h")]=self.box(4,1);g[7]["hc"][2]=40
    r,_=build(g,boxes);after=next(x for x in r if x["id"]=="9")
    for k in ("team","player_stable","player_role","player_recent","volume_recent","opponent_allowed"):self.assertEqual(before["sides"][0][k],after["sides"][0][k])
    self.assertNotEqual(before["sides"][0]["actual_a"],after["sides"][0]["actual_a"])
