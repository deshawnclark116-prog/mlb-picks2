import unittest
from copy import deepcopy
from nfl_grading_archive_recovery import reconcile

P={"season":2026,"week":5,"player_id":"x","team":"DAL","opponent":"PHI",
   "player":"Example Player","market":"rushing_yards","pick":"Projected 20 yards",
   "projected_median":20,"projected_mean":22,"logged_at":"2026-10-01T00:00:00Z"}
A={"season":2026,"week":5,"player_id":"x","team":"DAL","opponent":"PHI",
   "player":"Example Player","market":"rushing_yards","original_prediction":"Projected 20 yards",
   "predicted_median":20,"predicted_mean":22,"original_logged_at":"2026-10-01T00:00:00+00:00",
   "independently_verified_kickoff_utc":"2026-10-04T17:00:00Z",
   "kickoff_evidence":"INDEPENDENT_SCHEDULE_ONLY_OLD_LEDGER_HAS_NO_KICKOFF_FIELD",
   "game_id":"2026_05_PHI_DAL","status":"GRADED","actual_source":"NFLVERSE_PLAYER_GAMES","actual":0}
F={"schema":"NFL_NUMERICAL_FIRST_SEEN_FORWARD_GRADE_V1",
   "graded_at_utc":"2026-10-05T00:00:00Z","first_seen_count":0,"graded_count":0,
   "skipped_unverifiable_first_seen":{"UNVERIFIED_OR_MISSING_FIRST_SEEN_TIME":1},"results":[]}
def calc(p=P,a=A,f=F):
    return reconcile([p],f,{"schema":"NFL_FIRST_SEEN_ALL_SERVED_PREDICTIONS_GRADE_V1",
                           "asof_utc":"2026-10-04T23:00:00Z","all_predictions":[a]})

class Recovery(unittest.TestCase):
    def test_explicit_verified_zero_is_real(self):
        r=calc()
        self.assertEqual(r["recovered_legacy_numeric"],1)
        self.assertEqual(r["recovered_legacy_rows"][0]["actual"],0)
        self.assertEqual(r["historical_recovered_verified_count_admitted_by_this_report"],0)
        self.assertEqual(r["legacy_recovery_market_metrics"]["rushing_yards"]["pinball_loss_tau_0_50"],10)
    def test_unverified_actual_never_becomes_zero(self):
        r=calc(a={**A,"status":"NO_VERIFIED_PLAYER_MARKET_ACTUAL_NOT_ZERO","actual":None})
        self.assertEqual(r["recovered_legacy_numeric"],0)
    def test_malformed_kickoff_not_overwritten(self):
        self.assertEqual(calc(p={**P,"kickoff_utc":"invalid"})["recovered_legacy_numeric"],0)
    def test_postkickoff_rejected(self):
        timestamp="2026-10-04T18:00:00Z"
        self.assertEqual(calc(p={**P,"logged_at":timestamp},a={**A,"original_logged_at":timestamp})["recovered_legacy_numeric"],0)
    def test_opponent_conflict_rejected(self):
        self.assertEqual(calc(a={**A,"opponent":"NYG"})["recovered_legacy_numeric"],0)
    def test_original_projection_change_rejected(self):
        self.assertEqual(calc(a={**A,"predicted_median":21})["recovered_legacy_numeric"],0)
    def test_future_separate(self):
        p={**P,"kickoff_utc":"2026-10-11T17:00:00Z"}
        f={**F,"first_seen_count":1,"skipped_unverifiable_first_seen":{}}
        r=calc(p=p,f=f)
        self.assertEqual(r["future_kickoff_pending"],1)
        self.assertEqual(r["past_kickoff_pending"],0)
    def test_pending_current_collision_not_recovered(self):
        live={**P,"kickoff_utc":"2026-10-04T17:00:00Z"}
        f={**F,"first_seen_count":1}
        archive={"schema":"NFL_FIRST_SEEN_ALL_SERVED_PREDICTIONS_GRADE_V1",
                 "asof_utc":"2026-10-04T23:00:00Z","all_predictions":[A]}
        r=reconcile([P,live],f,archive)
        self.assertEqual(r["recovered_legacy_numeric"],0)
        self.assertEqual(r["full_current_key_collision_count"],1)

    def test_snapshot_count_mismatch(self):
        with self.assertRaises(ValueError):
            calc(f={**F,"first_seen_count":1})

if __name__=="__main__":unittest.main()
