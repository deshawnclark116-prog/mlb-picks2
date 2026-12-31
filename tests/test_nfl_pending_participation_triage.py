import unittest
from datetime import datetime,timezone
from nfl_pending_participation_triage import reconcile, second_pass, sensitivity

NOW=datetime(2026,12,31,12,tzinfo=timezone.utc)
def forecast(pid,market="rushing_yards",week=16,freeze="2026-12-26T14:00:00Z",kick="2026-12-26T18:00:00Z"):
    return {"season":2026,"week":week,"player_id":pid,"team":"KC","opponent":"DEN",
            "player":pid,"market":market,"first_seen_at_utc":freeze,"kickoff_utc":kick}
def game(week=16,day="2026-12-26",time="13:00",score="20"):
    return {"game_type":"REG","season":"2026","week":str(week),"game_id":f"game{week}",
            "home_team":"KC","away_team":"DEN","gameday":day,"gametime":time,
            "home_score":score,"away_score":score}
def snap(name,off=3):
    return {"game_type":"REG","season":"2026","week":"16","game_id":"game16",
            "team":"KC","opponent":"DEN","player":name,
            "offense_snaps":str(off),"defense_snaps":"0","st_snaps":"0",
            "pfr_player_id":name+"00"}
class TriageTests(unittest.TestCase):
    def test_positive_zero_missing_duplicate_and_row_conservation(self):
        rows=[forecast("Played"),forecast("Played","receiving_yards"),forecast("Zero"),
              forecast("Missing"),forecast("Duplicate"),forecast("Already")]
        out=reconcile(rows,[rows[-1]],[game()],
                      [snap("Played"),snap("Zero",0),snap("Duplicate"),snap("Duplicate")],NOW)
        self.assertEqual(out["pending_rows"],5)
        self.assertEqual(out["distinct_pending_player_event_keys"],4)
        self.assertEqual(out["forecast_rows_by_status"],{
            "POSITIVE_SNAP_PARTICIPATION_CANDIDATE":2,"EXPLICIT_ZERO_SNAPS_NOT_INACTIVE_PROOF":1,
            "SNAP_SOURCE_ABSENT":1,"SNAP_IDENTITY_AMBIGUOUS":1})
        self.assertEqual(out["new_grades"],0)
        self.assertTrue(all(not r["forecast_eligible_for_new_grade"] for r in out["rows"]))
    def test_schedule_conflict_precedence_and_future(self):
        rows=[forecast("Early"),forecast("Late",freeze="2026-12-26T17:00:00Z"),
              forecast("Future",week=17,freeze="2026-12-31T11:00:00Z",kick="2027-01-03T18:00:00Z"),
              forecast("TBD",week=18,freeze="2026-12-31T11:00:00Z",kick="2027-01-10T18:00:00Z")]
        out=reconcile(rows,[],[game(time="11:00"),game(17,"2027-01-03",score=""),
                               game(18,"2027-01-10","00:00",score="")],[],NOW)
        self.assertEqual([r["status"] for r in out["rows"]],[
          "SCHEDULE_REVISION_REQUIRES_REVIEW","SOURCE_KICKOFF_PRECEDES_OR_EQUALS_FORECAST",
          "FUTURE_SCHEDULED","SCHEDULE_TIME_UNASSIGNED"])
    def test_no_final_no_snap_claim(self):
        out=reconcile([forecast("Played")],[],[game(score="")],[snap("Played")],NOW)
        self.assertEqual(out["rows"][0]["status"],"SOURCE_FINAL_SCORE_UNAVAILABLE")
    def test_cross_team_or_bad_context_never_candidate(self):
        wrong=snap("Played");wrong["opponent"]="BUF"
        out=reconcile([forecast("Played")],[],[game()],[wrong],NOW)
        self.assertEqual(out["rows"][0]["status"],"SNAP_GAME_CONTEXT_CONFLICT")
    def test_duplicate_schedule_fails_closed(self):
        out=reconcile([forecast("Played")],[],[game(),game()],[snap("Played")],NOW)
        self.assertEqual(out["rows"][0]["status"],"SCHEDULE_MISSING_OR_AMBIGUOUS")
    def test_exact_crosswalk_and_explicit_zero_distinct_from_missing(self):
        a,b,c=forecast("101"),forecast("102"),forecast("103")
        a["player"]="Name A"; b["player"]="Name B"; c["player"]="Name C"
        snaps=[snap("Name A"),snap("Name B"),snap("Name C")]
        for i,x in enumerate(snaps): x["pfr_player_id"]=f"pfr{i}"
        out=reconcile([a,b,c],[],[game()],snaps,NOW)
        players=[{"gsis_id":f"gs{i}","espn_id":str(101+i),"pfr_id":f"pfr{i}"} for i in range(3)]
        stats=[{"season":"2026","week":"16","season_type":"REG","team":"KC",
                "opponent_team":"DEN","player_id":"gs0","rushing_yards":"0"},
               {"season":"2026","week":"16","season_type":"REG","team":"KC",
                "opponent_team":"BUF","player_id":"gs1","rushing_yards":"40"}]
        second_pass(out,players,stats,snaps)
        self.assertEqual(out["identity_outcome_evidence_counts"],{
            "EXACT_ID_POSITIVE_SNAPS_EXPLICIT_STAT_CANDIDATE":1,
            "EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED":2})
        self.assertEqual(out["rows"][0]["id_outcome_evidence"]["explicit_source_actual"],0)
        self.assertNotIn("explicit_source_actual",out["rows"][1]["id_outcome_evidence"])
        self.assertEqual(out["new_grades"],0)
    def test_normalized_name_does_not_override_provider_id(self):
        d=forecast("100");d["player"]="Played"
        snaps=[snap("Played")]
        out=reconcile([d],[],[game()],snaps,NOW)
        second_pass(out,[{"gsis_id":"other","espn_id":"999","pfr_id":"Played00"}],[],snaps)
        self.assertEqual(out["rows"][0]["id_outcome_evidence"]["status"],"FORECAST_ID_UNMAPPED_OR_AMBIGUOUS")
    def test_sensitivity_uses_actual_market_split_and_ties(self):
        graded=[{"market":"rushing_yards","actual":5,"median_original":4},
                {"market":"rushing_yards","actual":3,"median_original":3}]
        pending=[{"market":"rushing_yards","median_original":0,"status":"POSITIVE_SNAP_PARTICIPATION_CANDIDATE",
                  "id_outcome_evidence":{"status":"EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED","verified_id_snaps":[2,0,0]}},
                 {"market":"rushing_yards","median_original":2,"status":"SNAP_SOURCE_ABSENT",
                  "id_outcome_evidence":{"status":"EXACT_ID_NO_TERMINAL_OUTCOME_EVIDENCE"}}]
        report={"rows":pending}
        sensitivity(report,graded)
        m=report["sensitivity"]["by_market"]["rushing_yards"]
        self.assertEqual(m["strict_exceedance_bounds_all_pending_played"],[.25,.75])
        self.assertEqual(m["tie_aware_outer_bounds_all_pending_played"],[.25,1.0])
        self.assertEqual(m["hypothetical_confirmed_zero_only"]["ties"],2)
        self.assertEqual(m["hypothetical_confirmed_zero_only"]["strict_rate"],1/3)
if __name__=="__main__":
    unittest.main()
