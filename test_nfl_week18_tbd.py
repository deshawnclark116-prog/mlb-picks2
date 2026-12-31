import unittest
import hashlib
from datetime import datetime, timezone
from nfl_shadow_schedule import sanitize
from nfl_phase1d_schedule import parse_schedule, forecast_cutoff

class Week18Time(unittest.TestCase):
    def test_unassigned_schedule_never_acquires_an_imputed_cutoff(self):
        b=("game_id,season,game_type,week,gameday,gametime,home_team,away_team\n"
           "empty,2026,REG,18,2027-01-10,,KC,LV\n"
           "tbd,2026,REG,18,2027-01-10,TBD,KC,LV\n"
           "na,2026,REG,18,2027-01-10,NA,KC,LV\n"
           "midnight,2026,REG,18,2027-01-10,00:00,KC,LV\n"
           "assigned,2026,REG,18,2027-01-10,20:15,KC,LV\n").encode()
        sanitized, raw_sha, transform = sanitize(b, datetime(2026,12,31,tzinfo=timezone.utc))
        self.assertEqual(raw_sha, hashlib.sha256(b).hexdigest())
        self.assertIn('unassigned_regular_fixtures_excluded=4', transform)
        result=parse_schedule(sanitized)
        self.assertEqual(set(result),{"assigned"})
        self.assertEqual(result["assigned"]["kick"].isoformat(),"2027-01-11T01:15:00+00:00")
        self.assertEqual(forecast_cutoff(result["assigned"]["kick"],"T90").isoformat(),"2027-01-10T23:45:00+00:00")
if __name__=="__main__": unittest.main()
