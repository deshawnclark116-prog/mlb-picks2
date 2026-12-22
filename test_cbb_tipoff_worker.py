import unittest
import pandas as pd
from cbb_tipoff_worker import event_rows,pending
from datetime import datetime,timezone
from pathlib import Path
import tempfile
class TestDispatcher(unittest.TestCase):
    def test_schedule_and_pending(self):
        g=dict(game_id='1',game_date_time='2026-12-22T19:00:00Z',home_id='2',away_id='3',status_type_completed=False,status_type_state='pre',status_type_name='STATUS_SCHEDULED',home_display_name='A',away_display_name='B')
        events=event_rows(pd.DataFrame([g,dict(g,game_id='2',status_type_name='STATUS_POSTPONED'),dict(g,game_id='3',status_type_completed=True)]))
        self.assertEqual(len(events),1)
        with tempfile.TemporaryDirectory() as d:
            t=datetime(2026,12,22,16,55,tzinfo=timezone.utc)
            j=pending(events,t,Path(d),set());self.assertEqual(j[0]['status'],'due')
            (Path(d)/(j[0]['key']+'.json')).write_text('{}')
            self.assertEqual(len(pending(events,t,Path(d),set())),2)
    def test_missing_schema_fails(self):
        with self.assertRaises(ValueError):event_rows(pd.DataFrame([{'game_id':'1'}]))
if __name__=='__main__':unittest.main()
