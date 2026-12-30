import unittest
from grading_watchdog_live import transition, checked
class Tests(unittest.TestCase):
    def test_stable_no_write(self):
        good={"NFL":{"status":"PASS","count":10,"unit":"rows"}}
        a,c=transition({},good)
        self.assertEqual(len(c),1)
        self.assertEqual(transition(a,good),(a,[]))
    def test_failure_recovery_transition(self):
        a,_=transition({},{"NFL":{"status":"PASS","count":10,"unit":"rows"}})
        b,c=transition(a,{"NFL":{"status":"FAIL","reason":"missing"}})
        self.assertEqual(c[0]["status"],"FAIL")
        self.assertEqual(transition(b,{"NFL":{"status":"FAIL","reason":"missing"}}),(b,[]))
        d,c=transition(b,{"NFL":{"status":"PASS","count":11,"unit":"rows"}})
        self.assertEqual(c[0]["status"],"PASS")
    def test_regression(self):
        a,_=transition({},{"NBA":{"status":"PASS","count":10,"unit":"games"}})
        _,c=transition(a,{"NBA":{"status":"PASS","count":9,"unit":"games"}})
        self.assertEqual(c[0]["status"],"FAIL")
    def test_tennis_legacy_rejected(self):
        with self.assertRaises(ValueError):
            checked("Tennis",{"summary":{"total":0,"hits":0,"misses":0},"results":[],"by_market":{}})
if __name__=="__main__": unittest.main()
