import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from nfl_upset_research_v1 import build, feature, KEYS, BASE, EXTRA

class AsOfTests(unittest.TestCase):
    def test_target_and_same_day_scores_do_not_change_features(self):
        games=[]; stats=[]
        for i in range(1,6):
            g=dict(game_id=str(i),season=2023,week=i,game_type="REG",gameday=f"2023-09-{i:02}",home_team="A",away_team="B",home_score=20+i,away_score=10,home_rest=7,away_rest=7,location="Home",div_game=0,spread_line=3)
            if i==5:g["gameday"]="2023-09-04"
            games.append(g)
            for t in ("A","B"):
                stats.append(dict(game_id=str(i),team=t,passing_epa=2,rushing_epa=3,attempts=20,sacks_suffered=2,carries=15,passing_interceptions=1,fumbles_lost_total=0,def_qb_hits=6,def_sacks=2))
        f=pd.DataFrame(games);s=pd.DataFrame(stats)
        first=build(f,s)
        f.loc[f.week>=4,"home_score"]=999
        f.loc[f.week>=4,"spread_line"]=-99
        s.loc[s.game_id.isin(["4","5"]),"passing_epa"]=999
        second=build(f,s)
        pd.testing.assert_frame_equal(first[BASE+EXTRA],second[BASE+EXTRA])
        self.assertEqual(len(first),2)
    def test_missing_evidence_not_zero(self):
        nan={k:np.nan for k in KEYS}
        g=SimpleNamespace(location="Home",home_rest=7,away_rest=7,div_game=0,week=5)
        self.assertTrue(np.isnan(feature([nan],[nan],g)["home_pressure_mismatch"]))
    def test_no_price_inputs(self):
        self.assertFalse(any("spread" in x or "moneyline" in x or "odds" in x for x in BASE+EXTRA))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.example={"game_id":"test","home":"A","away":"B","kickoff_utc":"2026-12-21T18:00:00Z","captured_at_utc":"2026-12-21T17:00:00Z","evidence":[{"id":"one","team":"A","kind":"qb_practice","status":"reported","claim":"Limited practice","published_at_utc":"2026-12-20T18:00:00Z","source_url":"https://example.com/report"}]}
    def test_historical_or_postgame_capture_rejected(self):
        from nfl_upset_evidence_v1 import validate
        self.example["captured_at_utc"]="2026-12-21T18:00:00Z"
        with self.assertRaises(ValueError): validate(self.example)
    def test_source_after_capture_rejected(self):
        from nfl_upset_evidence_v1 import validate
        self.example["evidence"][0]["published_at_utc"]="2026-12-21T17:30:00Z"
        with self.assertRaises(ValueError): validate(self.example)
    def test_hypothesis_not_fact(self):
        from nfl_upset_evidence_v1 import validate
        self.example["evidence"][0]["kind"]="letdown"
        with self.assertRaises(ValueError): validate(self.example)
    def test_write_once(self):
        import tempfile
        from nfl_upset_evidence_v1 import freeze
        with tempfile.TemporaryDirectory() as d:
            freeze(self.example,d)
            with self.assertRaises(FileExistsError): freeze(self.example,d)
if __name__=="__main__": unittest.main()
