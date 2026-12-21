import tempfile,unittest,json
from datetime import datetime,timezone
from pathlib import Path
from nfl_v3_receipt import write_receipt
from nfl_v3_cluster_inference import cr2_intercept
class Diagnostics(unittest.TestCase):
    def test_equal_cluster_cr2(self):
        x=cr2_intercept([1,2,3,4,8,9],[1,1,2,2,3,3])
        self.assertAlmostEqual(x["df"],2)
        self.assertAlmostEqual(x["delta"],4.5)
    def test_receipt_key_quarantine_horizon_and_no_overwrite(self):
        now=datetime(2026,12,21,23,0,tzinfo=timezone.utc)
        m={"game_id":"g","model_name":"s","model_commit_sha":"a"*40,"horizon_bucket":"T90","run_id":"1",
           "kickoff":"2026-12-22T01:15:00Z","cutoff":"2026-12-21T23:45:00Z","generated_at":"2026-12-21T22:59:00Z","feature_asof":"2026-12-21T22:58:00Z",
           "sources":[{"timestamp_confidence":"VERIFIED_EXACT","published_at":"2026-12-21T22:50:00Z","captured_at":"2026-12-21T22:57:00Z"}]}
        good={"same_line_two_way_verified":True,"line":45.5,"over_odds":-110,"under_odds":-110,"book":"fixture","quote_timestamp":"2026-12-21T22:58:00Z","starter_verified":True,"prop_pulled":False}
        with tempfile.TemporaryDirectory() as root:
            path=write_receipt(root,m,[good],b"fixture",now)
            self.assertTrue(json.loads(path.read_text())["certified"])
            with self.assertRaises(FileExistsError):write_receipt(root,m,[{}],b"a",now)
            path=write_receipt(root,dict(m,run_id="2"),[{}],b"fixture",now)
            info=json.loads(path.read_text()); self.assertIn("uncertified_archive",str(path));self.assertIn("MISSING_TWO_WAY_ODDS",info["rejection_reason"])
            self.assertIn("MISSING_QUOTE_TS",info["rejection_reason"]);self.assertIn("UNVERIFIED_STARTER",info["rejection_reason"])
            self.assertTrue(write_receipt(root,dict(m,horizon_bucket="T24"),[good],b"fixture",now).exists())
            late=write_receipt(root,dict(m,run_id="3"),[good],b"fixture",datetime(2026,12,22,1,16,tzinfo=timezone.utc))
            self.assertIn("POST_KICKOFF",json.loads(late.read_text())["rejection_reason"])
if __name__=="__main__":unittest.main()
