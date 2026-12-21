import unittest,tempfile
from pathlib import Path
from cbb_tipoff_capture import schedule_jobs,certify,append_receipt

class TestTipoff(unittest.TestCase):
    def setUp(self):
        self.e=dict(game_id='g1',tip_utc='2026-12-22T01:00:00Z',status='scheduled',home_team_id='h',away_team_id='a')
        self.j=schedule_jobs([self.e],'2026-12-21T23:55:00Z')[1]
        self.p=dict(forecast=dict(game_id='g1',tip_utc=self.e['tip_utc'],home_team_id='h',away_team_id='a',model_version='CBB_HYBRID_V1',p_home_win=.62,projected_home_margin=4),
                    model_generated_utc='2026-12-21T23:57:00Z',input_retrieved_utc='2026-12-21T23:54:00Z')
    def test_due_and_cutoffs(self):
        jobs=schedule_jobs([self.e],'2026-12-21T23:55:00Z')
        self.assertEqual([(j['horizon'],j['status']) for j in jobs],[(120,'missed'),(60,'due'),(15,'future')])
        self.assertEqual(schedule_jobs([dict(self.e,status='cancelled')],'2026-12-21T23:55:00Z'),[])
        new=schedule_jobs([dict(self.e,tip_utc='2026-12-22T01:30:00Z')],'2026-12-21T23:55:00Z')
        self.assertNotEqual(new[1]['key'],jobs[1]['key'])
    def test_late_or_stale_rejected(self):
        for now in ('2026-12-21T23:56:00Z','2026-12-22T00:00:01Z'):
            with self.assertRaises(ValueError):certify(self.j,self.p,now)
        with self.assertRaises(ValueError):certify(self.j,dict(self.p,input_retrieved_utc='2026-12-21T23:00:00Z'),'2026-12-21T23:59:00Z')
    def test_quote_and_append(self):
        row=certify(self.j,self.p,'2026-12-21T23:59:00Z')
        self.assertEqual(row['odds_status'],'missing')
        q=dict(provider='src',bookmaker='book',event_id='x',game_id='g1',home_ml_american=-120,away_ml_american=110,bookmaker_last_update_utc='2026-12-21T23:56:00Z',retrieved_utc='2026-12-21T23:58:00Z',source_event_start_utc=self.e['tip_utc'])
        with_quote=certify(self.j,dict(self.p,quote=q),'2026-12-21T23:59:00Z')
        self.assertTrue(with_quote['eligible_for_market_evaluation'])
        invalid=certify(self.j,dict(self.p,quote=dict(q,away_ml_american=None)),'2026-12-21T23:59:00Z')
        self.assertEqual(invalid['odds_status'],'invalid_or_stale')
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(append_receipt(d,row),'created')
            p=next(Path(d).glob('*.json'));before=p.read_bytes()
            self.assertEqual(append_receipt(d,with_quote),'unchanged_existing')
            self.assertEqual(before,p.read_bytes())
if __name__=='__main__':unittest.main()
