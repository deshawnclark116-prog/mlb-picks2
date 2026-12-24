import unittest
from datetime import datetime, timezone, timedelta
from contract import source_receipt, observed_status, season_out_locks, rotation_exposure

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.t="2026-12-29T23:00:00Z"
        self.e=dict(game_id="1",home_id="11",away_id="22",tip_utc="2026-12-30T00:00:00Z",season=2027,conference="ACC",conference_game=True)
        self.r=dict(team_id="11",conference="ACC",scope="official_conference_report",state="submitted",
            retrieved_utc="2026-12-29T22:50:00Z",first_seen_utc="2026-12-29T22:51:00Z",published_utc=None,
            source_url="https://theacc.com/sports/2025/12/29/availability-reporting-mbb.aspx",identity_verified=True,matched_event=self.e,
            players=[dict(player_id="10",team_id="11",identity_verified=True,status="out",season_out_explicit=True)])
    def capture(self, **updates):
        return source_receipt(self.e,self.t,b"fixture",dict(self.r,**updates),"a"*64)
    def test_unknown_omitted(self):
        self.assertEqual(observed_status(self.capture(),"999"),"unknown_not_listed")
    def test_report_missing(self):
        r=self.capture(state="not_submitted",players=[])
        self.assertEqual(observed_status(r,"10"),"unknown_report_not_submitted")
    def test_late(self):
        with self.assertRaises(ValueError):self.capture(first_seen_utc="2026-12-29T23:00:01Z")
    def test_future_claim(self):
        with self.assertRaises(ValueError):self.capture(published_utc="2026-12-29T22:51:00Z")
    def test_wrong_event(self):
        with self.assertRaises(ValueError):self.capture(matched_event=dict(self.e,game_id="55"))
    def test_scope(self):
        with self.assertRaises(ValueError):self.capture(scope="nonconference")
    def test_unverified_player(self):
        with self.assertRaises(ValueError):self.capture(players=[dict(self.r["players"][0],identity_verified=False)])
    def test_persistent_lock(self):
        a=self.capture()
        b=self.capture(first_seen_utc="2026-12-29T22:52:00Z",players=[])
        self.assertIn((2027,"11","10"),season_out_locks([a,b],self.t))
        c=self.capture(first_seen_utc="2026-12-29T22:53:00Z",players=[dict(player_id="10",team_id="11",identity_verified=True,status="available",season_return_explicit=True)])
        self.assertNotIn((2027,"11","10"),season_out_locks([a,b,c],self.t))
        self.assertIn((2027,"11","10"),season_out_locks([a,b,c],"2026-12-29T22:52:30Z"))
    def test_wrong_source_status(self):
        e=dict(self.e,conference="BIG12")
        r=dict(self.r,conference="BIG12",matched_event=e,source_url="https://big12sports.com/sports/2026/1/1/MBBreporting.aspx",players=[dict(player_id="10",team_id="11",identity_verified=True,status="questionable")])
        with self.assertRaises(ValueError):source_receipt(e,self.t,b"fixture",r,"a"*64)
    def hist(self,minutes):
        out=[]
        t=datetime.fromisoformat("2026-12-29T00:00:00+00:00")
        for i,m in enumerate(minutes):
            day=t-timedelta(days=i+1)
            out.append(dict(team_id="11",player_id="10",season=2027,game_id=str(i),
                            game_tip_utc=day.isoformat(),final_first_seen_utc=(day+timedelta(hours=3)).isoformat(),
                            eligible=True,minutes_verified=True,final_verified=True,minutes=m,duration_minutes=40,confirmed_absence=m==0))
        return out
    def exp(self,ms,window=4,**kwargs):
        return rotation_exposure(self.hist(ms),self.t,"11","10",2027,window,**kwargs)
    def test_new_out(self):
        self.assertEqual(self.exp([30,30,30,30])["out_displacement_minutes_proxy"],30)
    def test_chronic_out(self):
        self.assertEqual(self.exp([0,0,0,0])["out_displacement_minutes_proxy"],0)
    def test_partial_absence(self):
        x=self.exp([0,0,30,30])
        self.assertEqual(x["weighted_minutes_per_team_game"],15)
        self.assertEqual(x["weighted_played_fraction"],.5)
    def test_unknown_coverage(self):
        h=self.hist([30,0,30,30]);h[1]["minutes_verified"]=False
        a=rotation_exposure(h,self.t,"11","10",2027,4)
        self.assertEqual(a["eligible_verified_games"],3)
        self.assertFalse(a["complete_window"])
    def test_return_candidate(self):
        self.assertEqual(self.exp([0,0,30,30])["return_candidate"],"potential_first_game_back")
        self.assertEqual(self.exp([30,0,30,30])["return_candidate"],"one_played_game_since_absence")
        self.assertIsNone(self.exp([30,30,0,30])["return_candidate"])
    def test_ot_normalization(self):
        h=self.hist([36]);h[0]["duration_minutes"]=45
        a=rotation_exposure(h,self.t,"11","10",2027,1)
        self.assertEqual(a["out_displacement_minutes_proxy"],32)
    def test_late_final_excluded(self):
        h=self.hist([30,30]);h[0]["final_first_seen_utc"]="2026-12-30T00:01:00Z"
        a=rotation_exposure(h,self.t,"11","10",2027,2)
        self.assertEqual(a["team_games_in_window"],2)
        self.assertEqual(a["eligible_verified_games"],1)
        self.assertFalse(a["complete_window"])

if __name__=="__main__":
    unittest.main()
