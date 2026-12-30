from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from cfb_pregame_schedule_archive import capture,preserve
NOW=datetime(2026,12,30,20,tzinfo=timezone.utc)
def payload(state="pre",date="2026-12-31T00:30:00Z"):
    return {"events":[{"id":"1","season":{"type":3},"week":{"number":1},"competitions":[
        {"id":"1","date":date,"status":{"type":{"state":state,"completed":False}},
         "competitors":[{"homeAway":"home","team":{"id":"2"}},{"homeAway":"away","team":{"id":"3"}}]}]}]}
class CaptureTests(unittest.TestCase):
    def test_postseason_pregame_capture(self):
        rows=capture(payload(),NOW,"test")
        self.assertEqual(len(rows),1);self.assertTrue(rows[0]["not_a_model_prediction"])
        self.assertEqual(rows[0]["source_event"]["season"]["type"],3)
    def test_in_progress_and_started_rejected(self):
        self.assertEqual(capture(payload("in"),NOW,"test"),[])
        self.assertEqual(capture(payload(date="2026-12-30T20:00:00Z"),NOW,"test"),[])
    def test_preserve_idempotent_and_revision_separate(self):
        with TemporaryDirectory() as t:
            p=Path(t);r=capture(payload(),NOW,"test")
            self.assertEqual(preserve(r,p),1);self.assertEqual(preserve(r,p),0)
            self.assertEqual(preserve(capture(payload(date="2026-12-31T01:00:00Z"),NOW,"test"),p),1)
if __name__=="__main__":unittest.main()
