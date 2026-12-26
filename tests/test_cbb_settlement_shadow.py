import unittest
from cbb_settlement_shadow import align, receipt_grade, final_source
TIP="2026-12-20T21:00:00Z"
G={"game_id":"1","tip_utc":TIP,"home_team_id":"10","away_team_id":"20","neutral_site":True}
F={"game_id":"1","tip_utc":TIP,"home_team_id":"20","away_team_id":"10","home_score":72,"away_score":80,"neutral_site":True,"completed":True}
class Test(unittest.TestCase):
    def test_reversal_requires_same_teams_neutral_and_score_evidence(self):
        self.assertEqual(align(G,F,[F]),((80,72),True,0))
        for invalid in ({**F,"home_team_id":"30"},{**F,"neutral_site":False},{**F,"tip_utc":"2026-12-20T20:00:00Z"}):
            with self.assertRaises(ValueError):align(G,invalid,[invalid])
        with self.assertRaises(ValueError):align(G,F,[{**F,"home_score":74}])
    def test_delayed_tip_only_with_matching_schedule(self):
        delayed={**F,"tip_utc":"2026-12-20T22:00:00Z"}
        self.assertEqual(align(G,delayed,[delayed]),((80,72),True,60))
        with self.assertRaises(ValueError):align(G,delayed,[F])
    def test_frozen_forecast_orientation(self):
        r={"game":{**G,"models":{"model":{"p_home_win":.7}},"score_models":{"model":{"home_margin":5,"total":151}}}}
        out=receipt_grade(r,80,72)["model"]
        self.assertTrue(out["correct"]);self.assertEqual(out["margin_abs_error"],3)
    def test_pending_does_not_grade(self):
        self.assertEqual(align(G,{**F,"completed":False},[]),(None,None,None))
if __name__=="__main__":unittest.main(verbosity=2)
