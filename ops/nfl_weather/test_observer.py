import unittest
from datetime import datetime,timedelta,timezone
from observer import phases, grid_intervals, open_meteo, eligible_events
UTC=timezone.utc
K=datetime(2026,12,25,18,tzinfo=UTC)
class Tests(unittest.TestCase):
    def test_exact_cutoff(self):
        self.assertEqual(phases(K,K-timedelta(minutes=90),"STATUS_SCHEDULED"),"T90")
        self.assertEqual(phases(K,K-timedelta(minutes=90)+timedelta(seconds=1),"STATUS_SCHEDULED"),"PRETIP_OTHER")
        self.assertEqual(phases(K,K-timedelta(hours=6),"STATUS_SCHEDULED"),"T6")
        self.assertEqual(phases(K,K-timedelta(hours=6,minutes=41),"STATUS_SCHEDULED"),"PRETIP_OTHER")
    def test_no_backfill(self):
        self.assertEqual(phases(K,K+timedelta(minutes=2),"STATUS_IN_PROGRESS"),"KICKOFF_WINDOW_POSTTIP")
        self.assertEqual(phases(K,K+timedelta(hours=2),"STATUS_HALFTIME"),"HALFTIME_OBSERVED")
        self.assertEqual(phases(K,K+timedelta(hours=4),"STATUS_FINAL"),"FINAL_SEEN_NOT_FINAL_PLUS_30")
    def test_precip_duration(self):
        g=grid_intervals({"properties":{"quantitativePrecipitation":{"uom":"wmoUnit:mm","values":[{"validTime":"2026-12-25T18:00:00+00:00/PT6H","value":25.4},{"validTime":"2026-12-25T19:00:00+00:00/PT1H","value":2.54}]}}},K)
        self.assertIsNone(g["quantitativePrecipitation"][0]["precip_rate_in_hr"])
        self.assertAlmostEqual(g["quantitativePrecipitation"][1]["precip_rate_in_hr"],.1)
    def test_gust_missing_not_zero(self):
        from observer import HOURS
        h={"time":["2026-12-25T18:00"]};h.update({f:[1] for f in HOURS});h["wind_gusts_10m"]=[None]
        r=open_meteo({"utc_offset_seconds":0,"hourly":h,"hourly_units":{"precipitation":"inch"}},K)[0]
        self.assertIsNone(r["values"]["wind_gusts_10m"])
        self.assertTrue(r["gust_missing"])
    def test_venue_not_in_registry(self):
        d={"events":[{"id":"1","competitions":[{"date":"2026-12-25T18:00Z","venue":{"fullName":"Unknown","address":{"city":"Chicago","state":"IL"}},"competitors":[{"homeAway":"home","team":{"abbreviation":"CHI"}},{"homeAway":"away","team":{"abbreviation":"GB"}}]}]}]}
        self.assertIsNone(list(eligible_events(d))[0]["venue_spec"])
if __name__=="__main__":unittest.main()
