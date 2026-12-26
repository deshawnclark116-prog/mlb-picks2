import unittest
from cfb_unresolved_shadow import identity,player_stat
R={"game_id":"1","team":"Team A","opponent":"Team B","logged_at":"2026-12-20T18:00Z","kickoff_utc":"2026-12-21T18:00Z","player_id":"5","market":"rushing_yards"}
H={"id":"1","season":{"type":3},"competitions":[{"id":"1","date":R["kickoff_utc"],"status":{"type":{"completed":True}},
          "competitors":[{"homeAway":"home","team":{"displayName":"Team A"},"score":"24"},{"homeAway":"away","team":{"displayName":"Team B"},"score":"20"}]}]}
class T(unittest.TestCase):
    def test_exact_bowl_identity(self):
        self.assertEqual(identity(R,H)[0],"FINAL_EVENT_IDENTITY_MATCH")
        self.assertEqual(identity({**R,"opponent":"TBD"},H)[0],"PREGAME_OPPONENT_UNCONFIRMED")
    def test_missing_player_not_zero(self):
        self.assertEqual(player_stat(R,{}),("PLAYER_NOT_IN_BOX",None))
        data={"boxscore":{"players":[{"team":{"displayName":"Team A"},"statistics":[{"name":"rushing","labels":["CAR","YDS"],"athletes":[{"athlete":{"id":"5"},"stats":["1","0"]}]}]}]}}
        self.assertEqual(player_stat(R,data),("EXACT_PLAYER_STAT_AVAILABLE",0))
if __name__=="__main__":unittest.main(verbosity=2)
