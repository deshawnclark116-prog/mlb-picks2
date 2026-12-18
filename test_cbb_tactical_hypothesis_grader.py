import unittest
from datetime import date
from cbb_tactical_hypothesis_grader import metric,grade
class TestGrade(unittest.TestCase):
 def test_metrics(self):
    b=dict(fga=60,fgm=30,tpa=20,tpm=10,to=12,poss=70,dr=25,half=33);b["or"]=10
    self.assertAlmostEqual(metric(b,b,"opponent_two_point_pct"),.5)
    self.assertAlmostEqual(metric(b,b,"rebound_share"),.5)
    self.assertAlmostEqual(metric(b,b,"own_turnover_rate"),12/70)
 def test_pending_and_exact_receipt(self):
    r=dict(id="g",sha="a"*64,h="1",a="2",seen="2026-12-18T02:00:00Z",tip="2026-12-19T00:00:00Z",g=None)
    e=dict(game_id="g",receipt_sha=r["sha"],team_id="1",side="h",source_url="https://school.test/article",source_observed_at="2026-12-18T08:00:00Z",frozen_at="2026-12-18T18:00:00Z",metric="rebound_share",direction="higher",reference="half_share",interpretation="hypothesis")
    frozen=grade([e],{"g":r},[],{});self.assertEqual(frozen[0]["status"],"pending")
    with self.assertRaises(ValueError):grade([dict(e,frozen_at=r["tip"])],{"g":r},[],{})
    r["g"]=["2026-12-19T03:00:00Z",80,70,"GRADED"];g=dict(id="g",day=date(2026,12,19),h="1",a="2",hs=80,completed=True);g["as"]=70
    b={"or":10,"dr":30};o={"or":10,"dr":20}
    self.assertEqual(grade([e],{"g":r},[g],{("g","1"):b,("g","2"):o},frozen)[0]["status"],"supported")
if __name__=="__main__":unittest.main()
