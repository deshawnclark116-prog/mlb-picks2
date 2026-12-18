import unittest
from cbb_market_price_probe import parse,grade,implied,result
class Tests(unittest.TestCase):
 def test_only_explicit_phases(self):
    p={"items":[{"provider":{"name":"DraftKings"},"homeTeamOdds":{"moneyLine":-150,"close":{"moneyLine":-140}},"awayTeamOdds":{"moneyLine":130,"close":{"moneyLine":120}}}]}
    x=parse(p,{"h":"1","a":"2"});self.assertNotIn("open",x["phases"]);self.assertEqual(x["phases"]["close"]["home"],-140)
 def test_live_rejected(self):
    p={"items":[{"provider":{"name":"DraftKings - Live Odds"},"homeTeamOdds":{"close":{"moneyLine":-140}},"awayTeamOdds":{"close":{"moneyLine":120}}}]}
    self.assertIsNone(parse(p,{"h":"1","a":"2"}))
 def test_payoff(self):
    self.assertAlmostEqual(implied(-200),2/3);self.assertEqual(result(-200,True),.5);self.assertEqual(result(150,True),1.5);self.assertEqual(result(150,False),-1)
    r=[dict(id="1",p=.7,g=["",80,70,"GRADED"])]
    q=[dict(id="1",price={"phases":{"close":{"home":-200,"away":170}}})]
    self.assertEqual(grade(r,q,"close")["target_-300_to_+300"]["roi"],.5)
