import json, tempfile, unittest
from pathlib import Path
from datetime import datetime,timezone
from nfl_v3_phase0_audit import scores,index,rankings,audit
from nfl_v3_freeze import freeze

class Tests(unittest.TestCase):
    def test_negative_zero_and_no_fake_crps(self):
        x=[dict(actual=-2,mean=1,median=0,p10=-3,p90=5),dict(actual=0,mean=1,median=0,p10=0,p90=5)]
        d=scores(x)
        self.assertEqual(d["negative_n"],1);self.assertEqual(d["zero_n"],1)
        self.assertEqual(d["median_mae"],1);self.assertIsNone(d["crps"])
    def test_duplicate_quarantine(self):
        r=dict(game_id="g",player_id="1",market="rush_yds")
        self.assertEqual(index([r,r],"v2"),({},2))
    def test_unknown_outcomes_not_ranked_as_losses(self):
        r=dict(game_id="g",player_id="1",market="rushing_yards",original_logged_at="2026-12-20T12:00:00Z",
               independently_verified_kickoff_utc="2026-12-20T18:00:00Z",model_prob=.8,original_line=24.5,
               original_prediction="OVER 24.5",status="GAME_NOT_YET_MATURE",season=2026,week=15)
        d=rankings([r]);b=d["rankings"]["raw"]["1-2"]
        self.assertEqual(b["candidates"],1);self.assertEqual(b["unresolved"],1);self.assertIsNone(b["hit_rate"])
        self.assertIsNone(d["market_ev"])
    def test_freeze_exclusive_cutoff_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"f.json";p=Path(tmp)/"p.json";sha="a"*40
            f.write_text(json.dumps({"sources":[{"timestamp_confidence":"VERIFIED_EXACT","published_at":"2026-12-20T11:00:00Z","captured_at":"2026-12-20T12:00:00Z"}]}))
            p.write_text(json.dumps({"game_id":"g","model_sha":sha,"generated_at":"2026-12-20T13:00:00Z"}))
            now=datetime(2026,12,20,14,tzinfo=timezone.utc)
            args=("g","model",sha,"2026-12-20T18:00:00Z","2026-12-20T12:00:00Z",f,p,tmp)
            self.assertTrue(freeze(*args,now=now).exists())
            with self.assertRaises(FileExistsError):freeze(*args,now=now)
            with self.assertRaises(ValueError):freeze(*args,now=datetime(2026,12,20,19,tzinfo=timezone.utc))
            f.write_text(json.dumps({"sources":[{"timestamp_confidence":"DATE_ONLY"}]}))
            with self.assertRaises(ValueError):freeze(*args,now=now)
if __name__=="__main__":unittest.main()
