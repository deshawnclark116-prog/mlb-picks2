import unittest
from nfl_identity_gate_shadow import log_receipt,snap_bucket,check_identity
class TestGate(unittest.TestCase):
    def setUp(self):
        self.o={"team":"GB","opp":"CHI","player":"A Smith Jr.","pos":"WR"}
        self.c={"candidate_gsis_id":"1","candidate_pfr_id":"S1"}
        self.files={"players.csv":[{"gsis_id":"1","pfr_id":"S1","display_name":"A Smith Jr."}],"roster_weekly_2026.csv":[{"season":"2026","week":"16","team":"GB","gsis_id":"1","full_name":"A Smith Jr.","position":"WR"}]}
        self.snaps=[{"season":"2026","week":"16","team":"GB","opponent":"CHI","pfr_player_id":"S1","game_id":"2026_16_GB_CHI","offense_snaps":"1","defense_snaps":"0","st_snaps":"0"},{"season":"2026","week":"16","team":"CHI","opponent":"GB","pfr_player_id":"S2","game_id":"2026_16_GB_CHI"}]
    def test_positive(self):self.assertEqual(check_identity(self.o,self.c,self.files,self.snaps)["identity_status"],"TEAM_WEEK_NAME_POSITION_MATCH_CANDIDATE")
    def test_position(self):
        self.o["pos"]="RB";self.assertEqual(check_identity(self.o,self.c,self.files,self.snaps)["identity_status"],"POSITION_CONFLICT_OR_AMBIGUOUS")
    def test_suffix(self):
        self.o["player"]="A Smith";self.assertEqual(check_identity(self.o,self.c,self.files,self.snaps)["identity_status"],"DUAL_ARCHIVED_NAME_AGREEMENT_UNPROVEN")
    def test_duplicate(self):
        self.snaps.append(self.snaps[0]);self.assertEqual(snap_bucket(self.o,"S1",self.snaps)["snap_status"],"SNAP_AMBIGUOUS_MULTI")
    def test_absence_no_false_zero(self):self.assertEqual(snap_bucket(self.o,"missing",self.snaps)["snap_status"],"SNAP_ABSENT_GAME_PRESENT_COMPLETENESS_UNPROVEN")
    def test_lag(self):self.assertEqual(snap_bucket(self.o,"S1",[])["snap_status"],"SNAP_GAME_MISSING_OR_LAGGED")
    def test_push(self):
        c="abcdef1234567890";raw=f"2026-12-24T18:00:18Z checkpoint rc=0 {c} To https://github.com/deshawnclark116-prog/mlb-picks2\n2026-12-24T18:00:18Z    1234567..abcdef1  HEAD -> nfl-shadow-state".encode()
        self.assertEqual(log_receipt(raw,c,"2026-12-25T18:00:00Z")["ci_push_utc"],"2026-12-24T18:00:18Z")
        with self.assertRaises(ValueError):log_receipt(raw,c,"2026-12-24T18:00:00Z")

class TestNHLGoalie(unittest.TestCase):
    def test_dressed_backup_not_played(self):
        from settlement_live_participation import goalie_participation
        box={"playerByGameStats":{"homeTeam":{"goalies":[{"playerId":1,"toi":"00:00"},{"playerId":2,"toi":"60:00"},{"playerId":3,"toi":None}]}}}
        self.assertEqual([r["status"] for r in goalie_participation(box)],["ZERO_TOI_DRESSED_NO_PLAY_EVIDENCE","POSITIVE_TOI","TOI_MISSING_OR_INVALID"])
