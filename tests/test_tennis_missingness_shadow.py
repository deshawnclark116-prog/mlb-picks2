import unittest
from tennis_missingness_shadow import profile,band
class TestMissingness(unittest.TestCase):
    def test_band(self):
        self.assertEqual(band(.65),"65–<70%");self.assertEqual(band(None),"UNKNOWN")
    def test_missingness_no_inferred_tier(self):
        r={"prediction_id":["atp","1","moneyline"],"legacy_comparison":"AUDIT_ONLY_NOT_IN_REGULAR_RECORD","original":{"tour":"atp","market":"moneyline","model_prob":.71,"start_time_utc":"2026-12-25T00:00:00Z"},"status":"EXISTING_SINGLE_SOURCE_AUDIT"}
        p=profile([r]);self.assertEqual(p["cohorts"]["AUDIT_ONLY"]["tour_tier"],{"NOT_RECORDED":1})
        self.assertNotIn("accuracy",p["cohorts"]["AUDIT_ONLY"])
