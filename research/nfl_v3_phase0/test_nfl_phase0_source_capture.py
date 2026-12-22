import tempfile,unittest,json,hashlib
from datetime import datetime,timezone
from nfl_phase0_source_capture import capture,cutoff_for
GAME='2026_16_HOU_PHI'
KICK='2026-12-25T01:15:00Z'
H='T90'
CUT='2026-12-24T23:45:00+00:00'
def fake_batch():
    h=dict(_batch='test',game_id=GAME,horizon=H,generated_at='2026-12-24T23:43:52Z',code_sha='a'*40,n=1,run_id='test')
    r=dict(id='row1',game_id=GAME,kickoff=KICK,horizon=H,cutoff=CUT,input_snapshots={'retrieval_ts':'2026-12-24T23:41:00Z','time_travel':False})
    b=('\n'.join(map(json.dumps,(h,r)))+'\n').encode()
    return b+(json.dumps(dict(_footer=True,n=1,sha256=hashlib.sha256(b).hexdigest()))+'\n').encode()
def clock(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
class TestProducer(unittest.TestCase):
    def test_cutoff_generic(self):self.assertEqual(cutoff_for(KICK,H),CUT)
    def test_timely_model_only_not_certified(self):
        with tempfile.TemporaryDirectory() as d:
            p=capture(d,fake_batch(),'v2_joint',GAME,KICK,H,'test1',_test_clock=clock('2026-12-24T23:44:00Z'))
            x=json.loads(p.read_text());self.assertTrue(x['metadata']['producer_capture_timely']);self.assertFalse(x['certified']);self.assertIn('MISSING_TWO_WAY_ODDS',x['rejection_reason']);self.assertNotIn('POST_HORIZON_CAPTURE',x['rejection_reason'])
    def test_no_late_or_rewrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=capture(d,fake_batch(),'v2_joint',GAME,KICK,H,'test2',_test_clock=clock('2026-12-25T02:00:00Z'))
            x=json.loads(p.read_text());self.assertFalse(x['metadata']['producer_capture_timely']);self.assertIn('POST_KICKOFF',x['rejection_reason'])
            self.assertIn('POST_HORIZON_CAPTURE',x['rejection_reason'])
            with self.assertRaises(FileExistsError):capture(d,fake_batch(),'v2_joint',GAME,KICK,H,'test2',_test_clock=clock('2026-12-24T23:44:00Z'))
    def test_serving_non_mnf(self):
        with tempfile.TemporaryDirectory() as d:
            raw=json.dumps(dict(generated_at_utc='2026-12-24T23:43:52Z',model_commit_sha='a'*40,feature_asof='2026-12-24T23:41:00Z',scheduled_games=[dict(away_team='HOU',home_team='PHI',kickoff_utc=KICK)],picks=[dict(team='HOU',opponent='PHI',kickoff_utc=KICK)])).encode()
            p=capture(d,raw,'serving',GAME,KICK,H,'test3',_test_clock=clock('2026-12-24T23:44:00Z'))
            x=json.loads(p.read_text());self.assertEqual(len(x['rows']),1);self.assertNotIn('SCHEDULE_MISMATCH',x['rejection_reason'])
if __name__=='__main__':unittest.main()
