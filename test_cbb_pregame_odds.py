import copy,json,tempfile,unittest
from pathlib import Path
from cbb_pregame_odds import *
from cbb_tipoff_capture import certify
class OddsTest(unittest.TestCase):
 def setUp(self):
    self.j=dict(game_id='123',home_team_id='1',away_team_id='2',tip_utc='2026-12-22T23:30:00Z',cutoff_utc='2026-12-22T21:30:00Z',start_utc='2026-12-22T21:22:00Z',horizon=120,key='123__20261222T233000Z__T120')
    self.f=dict(self.j,home='Villanova Wildcats',away='Providence Friars',model_version='CBB_HYBRID_V1',p_home_win=.6,projected_home_margin=3)
    self.e=dict(id='source-id',sport_key=SPORT,home_team='Villanova Wildcats',away_team='Providence Friars',commence_time=self.j['tip_utc'],bookmakers=[dict(key=BOOK,last_update='2026-12-22T21:21:00Z',markets=[dict(key='h2h',last_update='2026-12-22T21:20:00Z',outcomes=[dict(name=self.f['home'],price=1.8),dict(name=self.f['away'],price=2.05)])])])
 def q(self,rows=None,when='2026-12-22T21:23:00Z'):return quote_for(self.j,self.f,[self.e] if rows is None else rows,when,'a'*64)
 def test_valid(self):
    q=self.q();self.assertAlmostEqual(q['p_home_no_vig'],(1/1.8)/(1/1.8+1/2.05))
    x=certify(self.j,dict(forecast=self.f,input_retrieved_utc='2026-12-22T21:22:10Z',model_generated_utc='2026-12-22T21:24:00Z',quote=q),'2026-12-22T21:25:00Z');self.assertTrue(x['eligible_for_market_evaluation'])
 def test_missing_market_timestamp(self):
    self.e['bookmakers'][0]['markets'][0].pop('last_update');self.assertIsNone(self.q())
 def test_stale(self):
    self.e['bookmakers'][0]['markets'][0]['last_update']='2026-12-22T20:40:00Z';self.assertIsNone(self.q())
 def test_future_market(self):
    self.e['bookmakers'][0]['markets'][0]['last_update']='2026-12-22T21:24:00Z';self.assertIsNone(self.q())
 def test_late(self):self.assertIsNone(self.q(when='2026-12-22T21:31:00Z'))
 def test_ambiguous(self):self.assertIsNone(self.q([self.e,copy.deepcopy(self.e)]))
 def test_swapped(self):
    self.e['home_team'],self.e['away_team']=self.e['away_team'],self.e['home_team'];self.assertIsNone(self.q())
 def test_official_tip(self):
    self.e['commence_time']='2026-12-23T00:00:00Z';self.assertIsNone(self.q())
 def test_one_side(self):
    self.e['bookmakers'][0]['markets'][0]['outcomes'].pop();self.assertIsNone(self.q())
 def test_missing_book_timestamp(self):
    self.e['bookmakers'][0].pop('last_update');q=self.q();self.assertIsNone(q['bookmaker_last_update_utc'])
    x=certify(self.j,dict(forecast=self.f,input_retrieved_utc='2026-12-22T21:22:10Z',model_generated_utc='2026-12-22T21:24:00Z',quote=q),'2026-12-22T21:25:00Z');self.assertTrue(x['eligible_for_market_evaluation'])
 def test_book_stale_market_fresh(self):
    self.e['bookmakers'][0]['last_update']='2026-12-22T20:00:00Z';self.assertIsNotNone(self.q())
 def test_decimal_not_rounded(self):
    self.e['bookmakers'][0]['markets'][0]['outcomes'][0]['price']=1.837
    self.assertEqual(self.q()['home_ml_decimal'],1.837)
 def test_bad_decimal(self):
    self.e['bookmakers'][0]['markets'][0]['outcomes'][0]['price']=1
    self.assertIsNone(self.q())
 def test_budget(self):
    with tempfile.TemporaryDirectory() as tmp:
      d=Path(tmp);t=utc('2026-12-22T21:23:00Z');general=[self.j];early=[dict(self.j,horizon=15,tip_utc='2026-12-22T21:30:00Z')];peak=[dict(self.j,horizon=15)]
      # 6:30 Eastern is the evening-reserved window
      for i in range(2):(d/f'2026-12-22T21000{i}Z.json').write_text('{}')
      self.assertEqual(permitted(d,t,general),(False,'reserved_T15'))
      self.assertTrue(permitted(d,t,early)[0])
      (d/'2026-12-22T210003Z.json').write_text('{}')
      self.assertEqual(permitted(d,t,early),(False,'reserved_evening_T15'))
      self.assertTrue(permitted(d,t,peak)[0])
      (d/'2026-12-23T000000Z.json').write_text('{}')
      t=utc('2026-12-23T00:30:00Z')
      self.assertEqual(permitted(d,t,peak),(False,'daily_cap')) # UTC midnight is still same Eastern day
      t=utc('2026-12-23T14:00:00Z');self.assertTrue(permitted(d,t,general)[0])
      (d/'2026-12-23T130000Z.json').write_text('{"remaining":99}');self.assertEqual(permitted(d,t,general),(False,'quota_reserve'))
if __name__=='__main__':unittest.main()
