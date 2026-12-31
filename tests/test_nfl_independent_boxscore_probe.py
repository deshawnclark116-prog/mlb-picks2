import unittest
from nfl_independent_boxscore_probe import final_ok,inspect_box
class BoxTest(unittest.TestCase):
    def test_exact_final_score_and_balanced_missing_is_not_zero(self):
        g={"home_team":"KC","away_team":"DEN","home_score":"20","away_score":"10"}
        payload={"header":{"competitions":[{"id":"100","status":{"type":{"completed":True,"state":"post"}},
          "competitors":[{"team":{"abbreviation":"KC"},"homeAway":"home","score":"20"},
                         {"team":{"abbreviation":"DEN"},"homeAway":"away","score":"10"}]}]},
          "boxscore":{"players":[{"team":{"abbreviation":"KC"},"statistics":[
              {"name":"rushing","labels":["CAR","YDS"],"athletes":[{"athlete":{"id":"5"},"stats":["2","7"]}]},
              {"name":"defensive","labels":["TOT"],"athletes":[{"athlete":{"id":"7"},"stats":["1"]}]}]},
              {"team":{"abbreviation":"DEN"},"statistics":[]}],
             "teams":[{"team":{"abbreviation":"KC"},"statistics":[{"name":"rushingYards","displayValue":"7"}]}]}}
        self.assertTrue(final_ok(payload,g,"100"))
        self.assertFalse(final_ok(payload,g,"101"))
        z=inspect_box(payload,g,"KC","7","rushing_yards")
        self.assertEqual(z["status"],"ESPN_MARKET_ABSENT_BALANCED_CATEGORY")
        self.assertIsNone(z["explicit_actual"])
        self.assertTrue(z["explicit_stat_group_appearance"])
        self.assertEqual(inspect_box(payload,g,"KC","5","rushing_yards")["explicit_actual"],7)
if __name__=="__main__":unittest.main()
