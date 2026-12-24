import unittest
from payload_guard import classify, conflicting_nonempty_hashes, regulation_minutes

class PayloadTests(unittest.TestCase):
    def test_html(self):
        self.assertEqual(classify("text/html",b'<!doctype html><html><div id="root"></div></html>',"official_conference_report")["state"],"APP_SHELL_UNRESOLVED")
    def test_html_wrong_type(self):
        self.assertEqual(classify("application/json",b'<html>loader</html>',"official_conference_report")["state"],"APP_SHELL_UNRESOLVED")
    def test_empty_scope(self):
        c=lambda scope,e=None:classify("application/json",b'[]',scope,e)["state"]
        self.assertEqual(c("nonconference"),"NO_APPLICABLE_REPORT")
        self.assertEqual(c("official_conference_report"),"EMPTY_DATA_UNEXPLAINED")
        self.assertEqual(c("official_conference_report","explicit_not_submitted"),"REPORT_NOT_SUBMITTED")
    def test_config(self):
        self.assertFalse(classify("application/json",b'{"config":"x"}',"official_conference_report")["certified"])
    def test_mime(self):
        self.assertEqual(classify("text/plain",b'[]',"official_conference_report")["state"],"NON_DATA_CONTENT_TYPE")
    def test_duplicate(self):
        def r(c,b):
            return dict(classify("application/json",b,"official_conference_report"),conference=c)
        self.assertEqual(conflicting_nonempty_hashes([r("ACC",b'[]'),r("SEC",b'[]')]),{})
        self.assertEqual(len(conflicting_nonempty_hashes([r("ACC",b'[1]'),r("SEC",b'[1]')])),1)
    def test_team_200(self):
        self.assertAlmostEqual(sum(regulation_minutes({str(i):39.8 for i in range(5)},40,True).values()),200)
        self.assertAlmostEqual(sum(regulation_minutes({str(i):45.0 for i in range(5)},45,True).values()),200)
    def test_missing_minutes(self):
        with self.assertRaises(ValueError):regulation_minutes({str(i):30.0 for i in range(5)},40,True)
        with self.assertRaises(ValueError):regulation_minutes({str(i):40.0 for i in range(5)},40,False)
if __name__=="__main__":unittest.main()
