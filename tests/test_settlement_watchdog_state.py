import tempfile,unittest
from pathlib import Path
from settlement_watchdog_state import BreakerStore
class StateTest(unittest.TestCase):
    def test_persists_across_runners_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'durable.sqlite'
            a=BreakerStore(p);a.observe('NHL','job1','2026-12-26T18:00:00Z',contract_error=True);a.close()
            b=BreakerStore(p);b.observe('NHL','job2','2026-12-26T19:00:00Z',contract_error=True);b.close()
            c=BreakerStore(p);self.assertEqual(c.observe('NHL','job2','2026-12-26T19:00:00Z',contract_error=True)[0],2)
            self.assertEqual(len(c.pending()),1)
            c.observe('NHL','job3','2026-12-26T20:00:00Z',contract_error=True)
            self.assertEqual(len(c.pending()),1)
            c.acknowledge(c.pending()[0][0],'2026-12-26T20:01:00Z')
            self.assertEqual(c.pending(),[])
            c.observe('NHL','job4','2026-12-26T21:00:00Z',success=True)
            self.assertEqual(c.observe('NHL','job5','2026-12-26T22:00:00Z',contract_error=True)[0],1)
            c.close()
    def test_different_provider_does_not_trip(self):
        with tempfile.TemporaryDirectory() as d:
            a=BreakerStore(Path(d)/'db');a.observe('A','one','2026-12-26T18:00:00Z',contract_error=True);a.observe('B','two','2026-12-26T18:00:00Z',contract_error=True);self.assertEqual(a.pending(),[]);a.close()
if __name__=='__main__':unittest.main()
