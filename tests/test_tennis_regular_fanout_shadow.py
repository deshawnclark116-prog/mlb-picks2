import unittest,tempfile,json
from pathlib import Path
from tennis_regular_fanout_shadow import fixture,grade,legacy_probe,archived_candidate,append_events,sha,canon
class Fanout(unittest.TestCase):
    def test_four_routes(self):
        picks,boards=fixture()
        from tennis_firstseen_production_backtest import finalized_by_id
        for p in picks:
            g,reason=grade(p,finalized_by_id(boards[p["tour"]],p["tour"])[p["competition_id"]])
            self.assertIsNone(reason);self.assertEqual(g["result"],"WIN")
    def test_append_and_quarantine(self):
        p=fixture()[0][0]
        r={"original":p,"original_sha256":sha(canon(p)),"prediction_id":[p["tour"],p["competition_id"],p["market"]],"status":"FINAL_INCOMPLETE_RETIREMENT_OR_WALKOVER","legacy_comparison":"NEITHER_RECORD_HAS_ACCEPTED_GRADE"}
        e=archived_candidate(r);self.assertEqual(e["status"],"QUARANTINED");self.assertIsNone(e["source_outcome"])
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/"events";self.assertEqual(append_events(out,[e]),1);before=out.read_bytes();self.assertEqual(append_events(out,[e]),0);self.assertEqual(out.read_bytes(),before)
    def test_bad_hash(self):
        with self.assertRaises(ValueError):archived_candidate({"original":{},"original_sha256":"bad"})
