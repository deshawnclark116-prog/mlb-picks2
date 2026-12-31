import unittest
from nfl_pending_zero_evidence import scan
class ScanTests(unittest.TestCase):
    def test_balanced_absence_is_not_grade_and_market_role_flagged(self):
        rows=[]
        for pid in ("P1","P2"):
            rows.append({"canonical_game_id":"g","player_id":pid,"market":"rushing_yards","team":"KC","opponent":"DEN",
                "season":2026,"week":16,"id_outcome_evidence":{"status":"EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED",
                "gsis_id":pid,"verified_id_snaps":[5,0,0]}})
        plays=[{"game_id":"g","play_id":"1","total_home_score":"20","total_away_score":"10","posteam":"KC",
                "rushing_yards":"3","rusher_player_id":"P2","receiver_player_id":"","desc":"rush"}]
        schedule=[{"game_id":"g","home_score":"20","away_score":"10"}]
        stats=[{"season":"2026","week":"16","season_type":"REG","team":"KC","opponent_team":"DEN","rushing_yards":"3","receiving_yards":"0"}]
        result=scan({"rows":rows},schedule,plays,stats,plays[0].keys())
        self.assertEqual(result["counts"],{"NO_MARKET_ID_EVENT_SHARED_SOURCE_BALANCED_NOT_SETTLED":1,"MARKET_ROLE_EVENT_REQUIRES_MANUAL_REVIEW":1})
        self.assertEqual(result["new_grades"],0)
        self.assertTrue(all(not x["verified_played_zero"] for x in result["details"]))
        schedule[0]["home_score"]="22"
        result=scan({"rows":rows},schedule,plays,stats,plays[0].keys())
        self.assertEqual(result["counts"],{"PBP_FINAL_OR_UNIQUE_PLAY_GATE_UNMET":2})
if __name__=="__main__":unittest.main()
