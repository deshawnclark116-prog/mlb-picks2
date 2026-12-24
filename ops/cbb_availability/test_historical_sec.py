import json,unittest
from historical_sec import extract
def row(i,g):return dict(Team="Fixture",Week="Sat, 14 Feb 2026 00:00:00 GMT",Opponent="vs. Opponent",Number="#11",Player="Fixture Player",InitialStatus=i,GamedayStatus=g)
class SecArchiveTests(unittest.TestCase):
    def test_merge_split_stages(self):
        d=extract(json.dumps([row("Out","-"),row("-","Out")]).encode())
        self.assertEqual(d["raw_n"],2)
        self.assertEqual(d["parsed_keys_n"],1)
        self.assertEqual(d["rows"][0]["initial_raw"],"Out")
        self.assertEqual(d["rows"][0]["gameday_raw"],"Out")
        self.assertFalse(d["rows"][0]["certified_pretip"])
        self.assertIsNone(d["rows"][0]["published_utc"])
    def test_conflict(self):
        d=extract(json.dumps([row("Out","-"),row("Probable","-")]).encode())
        self.assertEqual(len(d["conflicts"]),1)
        self.assertFalse(d["rows"])
    def test_missing_stage_unknown(self):
        d=extract(json.dumps([row("-","Out")]).encode())
        self.assertIsNone(d["rows"][0]["initial_raw"])
    def test_bad_status(self):
        d=extract(json.dumps([row("Invented","Out")]).encode())
        self.assertEqual(len(d["errors"]),1)
if __name__=="__main__":unittest.main()
