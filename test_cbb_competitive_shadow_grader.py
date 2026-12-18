import unittest
from copy import deepcopy
from cbb_competitive_shadow_grader import run
class TestShadow(unittest.TestCase):
    def setUp(self):
        self.r=dict(id="g",sha="sha",tip="2026-12-19T01:00:00Z",seen="2026-12-18T02:00:00Z",home="H",away="A",p=.60,g=["2026-12-19T04:00:00Z",60,70,"GRADED"])
        self.s=dict(frozen_at="2026-12-18T23:00:00Z",games=[dict(game_id="g",receipt_sha="sha",tip=self.r["tip"],baseline_observed=self.r["seen"],home="H",away="A",probabilities=dict(champion=.6,dynamic_rotation=.4),price_snapshot=dict(receipt_sha="sha",game_id="g",model_home=.6,home_ml=-150,away_ml=130))])
    def test_grade(self):
        z=run(self.s,[self.r]);self.assertEqual(z["graded"],1)
        self.assertEqual(z["cohorts"]["all"]["dynamic_rotation"]["fixed"],1)
        self.assertEqual(z["cohorts"]["both_sides_target"]["dynamic_rotation"]["paper"]["wins"],1)
    def test_pending(self):
        self.r["g"]=None;self.assertEqual(run(self.s,[self.r])["pending"],["g"])
    def test_reject_late_or_mismatch(self):
        self.s["frozen_at"]=self.r["tip"]
        with self.assertRaises(ValueError):run(self.s,[self.r])
        self.s["frozen_at"]="2026-12-18T23:00:00Z";self.s["games"][0]["receipt_sha"]="bad"
        with self.assertRaises(ValueError):run(self.s,[self.r])
if __name__=="__main__":unittest.main()
