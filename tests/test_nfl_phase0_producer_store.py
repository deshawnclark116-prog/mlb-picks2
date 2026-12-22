import tempfile,unittest,json
from pathlib import Path
from datetime import datetime,timedelta,timezone
from nfl_phase0_producer_store import ProducerStore
from research.nfl_v3_phase0.nfl_phase0_source_capture import cutoff_for

class TestLiveStore(unittest.TestCase):
    def test_finalized_exact_bytes_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            now=datetime.now(timezone.utc);kick=now+timedelta(minutes=92)
            gid='2026_16_HOU_PHI'
            k=kick.isoformat();h='T90'
            st=ProducerStore(tmp,{gid:kick})
            header=dict(game_id=gid,horizon=h,generated_at=now.isoformat(),code_sha='a'*40,run_id='live:fixture')
            row=dict(id='row',game_id=gid,kickoff=k,horizon=h,cutoff=cutoff_for(k,h),
                input_snapshots=dict(retrieval_ts=(now-timedelta(seconds=5)).isoformat(),time_travel=False))
            self.assertEqual(st.append_batch('fixture',header,[row])['written'],1)
            p=list((Path(tmp)/'phase0_producer_receipts').rglob('*.json'))
            receipts=[json.loads(f.read_text()) for f in p]
            r=next(r for r in receipts if 'metadata' in r)
            self.assertTrue(r['metadata']['producer_capture_timely'])
            self.assertFalse(r['certified'])
            self.assertEqual(r['rows'],[row])
            files={str(f):f.read_bytes() for f in (Path(tmp)/'phase0_producer_receipts').rglob('*') if f.is_file()}
            self.assertEqual(st.append_batch('fixture',header,[row])['written'],0)
            self.assertEqual(files,{str(f):f.read_bytes() for f in (Path(tmp)/'phase0_producer_receipts').rglob('*') if f.is_file()})
if __name__=='__main__':unittest.main()
