import unittest
from nhl_december_recovery import final_box, verify_pbp, evaluate_player, espn_final, espn_players

START="2026-12-18T00:00:00Z"

def fixture():
    score={"id":123,"gameState":"OFF","startTimeUTC":START,"homeTeam":{"abbrev":"CHI","score":2},
           "awayTeam":{"abbrev":"BUF","score":1}}
    box=dict(score,playerByGameStats={})
    for s,offset in (("awayTeam",0),("homeTeam",20)):
        box["playerByGameStats"][s]={"forwards":[{"playerId":offset+i,"points":0,"sog":0} for i in range(1,13)],
              "defense":[{"playerId":offset+i,"points":0,"sog":0} for i in range(13,19)],
              "goalies":[{"playerId":offset+19,"saveShotsAgainst":"22/23"}]}
    return score,box

class Recovery(unittest.TestCase):
    def test_box_exact_game_and_score(self):
        s,b=fixture();p=final_box(s,b)
        self.assertEqual(len(p),38);self.assertEqual(p["19"]["stats"]["goalie_saves"],22)
        with self.assertRaises(ValueError):final_box(s,{**b,"id":124})
        with self.assertRaises(ValueError):final_box(s,{**b,"homeTeam":{"abbrev":"CHI","score":5}})
    def test_no_missing_participant_as_zero(self):
        s,b=fixture();p=final_box(s,b)
        game={"players":p,"pbp_mismatches":{},"espn_players":{},"score_quorum":True}
        self.assertEqual(evaluate_player(999,"BUF","shots_on_goal","",game),("PARTICIPATION_UNVERIFIED",None,{}))
        self.assertEqual(evaluate_player(1,"CHI","shots_on_goal","",game),("IDENTITY_UNRESOLVED",None,{}))
        self.assertEqual(evaluate_player(1,"BUF","shots_on_goal","",game)[0:2],("SINGLE_SOURCE_PROVISIONAL",0))
    def test_independent_stat_quorum(self):
        s,b=fixture();game={"players":final_box(s,b),"pbp_mismatches":{},"espn_players":{("BUF","playerone"):[{"shots_on_goal":0}]},"score_quorum":True}
        self.assertEqual(evaluate_player(1,"BUF","shots_on_goal","Player One",game)[0:2],("VERIFIED_FINAL",0))
        game["espn_players"][("BUF","playerone")]=[{"shots_on_goal":1}]
        self.assertEqual(evaluate_player(1,"BUF","shots_on_goal","Player One",game)[0:2],("SOURCE_DISAGREEMENT",None))
    def test_shootout_excluded(self):
        s,b=fixture();p=final_box(s,b)
        pbp=dict(s,plays=[{"typeDescKey":"goal","periodDescriptor":{"periodType":"SO"},"details":{"scoringPlayerId":1}}])
        self.assertEqual(verify_pbp(s,pbp,p),{})
        pbp["plays"].append({"typeDescKey":"shot-on-goal","periodDescriptor":{"periodType":"REG"},"details":{"shootingPlayerId":1}})
        self.assertIn(("1","shots_on_goal"),verify_pbp(s,pbp,p))
    def test_espn_box_missing_and_exact_stat(self):
        self.assertEqual(dict(espn_players({})),{})
        d={"boxscore":{"players":[{"team":{"abbreviation":"BUF"},"statistics":[{"labels":["S","SOG","G","A"],"keys":["shotsTotal","shootoutGoals","goals","assists"],"athletes":[{"athlete":{"displayName":"Player One"},"stats":["2","0","1","0"]}]}]}]}}
        self.assertEqual(espn_players(d)[("BUF","playerone")],[{"shots_on_goal":2,"points":1}])

if __name__=="__main__":unittest.main(verbosity=2)
