import unittest
from datetime import date
import numpy as np
from cbb_game_state_research import state_from_events,situation,build
def feeds():
    rows=[]
    for p in (1,2):
        for i in range(41):
            h=(p-1)*40+i;a=(p-1)*30+int(i*.75)
            rows.append((p,1200-i*30,h,a))
    return rows
class Tests(unittest.TestCase):
 def test_score_states(self):
    s=state_from_events(feeds(),80,60)
    self.assertEqual(s["half"],10);self.assertEqual(s["reg"],20);self.assertEqual(s["first10"],5)
    self.assertIsNone(state_from_events(feeds(),81,60))
 def test_reject_corrupt(self):
    x=feeds();x[10]=(1,900,99,99);self.assertIsNone(state_from_events(x,80,60))
 def test_no_coverage(self):self.assertIsNone(situation([{"state":None} for _ in range(16)]))
 def test_no_target_leakage(self):
    s=state_from_events(feeds(),80,60)
    gs=[dict(id=str(d),season=2027,day=date(2026,12,d),h="1",a="2",hs=80,as_=60,margin=20,neutral=False,state=s.copy()) for d in range(1,11)]
    r,_=build(gs);old=next(x for x in r if x["id"]=="9")
    gs[7]["state"]["half"]=-40;gs[8]["state"]["half"]=-60;gs[8]["margin"]=-10
    r,_=build(gs);new=next(x for x in r if x["id"]=="9")
    for k in ("base","segment","conditional"):self.assertEqual(old[k],new[k])
    self.assertNotEqual(old["y"],new["y"])
if __name__=="__main__":unittest.main()
