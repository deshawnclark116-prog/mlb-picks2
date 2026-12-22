import copy, tempfile, unittest
from pathlib import Path
from cbb_closing_attachment import *
class Contract(unittest.TestCase):
    def setUp(self):
        self.j=dict(game_id='123',home_team_id='1',away_team_id='2',tip_utc='2026-12-22T21:00:00Z',cutoff_utc='2026-12-22T20:45:00Z',start_utc='2026-12-22T20:37:00Z',horizon=15,key='123__20261222T210000Z__T15')
        self.r=dict(job=self.j,first_seen_utc='2026-12-22T20:44:00Z',model_generated_utc='2026-12-22T20:42:00Z',input_retrieved_utc='2026-12-22T20:38:00Z',forecast=dict(self.j,model_version='CBB_HYBRID_V1'))
        self.r['receipt_sha256']=digest(self.r)
        self.s={'header':{'id':'123','competitions':[{'id':'123','date':self.j['tip_utc'],'status':{'type':{'completed':True,'state':'post','name':'STATUS_FINAL'}},'competitors':[{'homeAway':'home','team':{'id':'1'},'score':'80'},{'homeAway':'away','team':{'id':'2'},'score':'73'}]}]}}
        self.o={'items':[{'provider':{'id':'100','name':'DraftKings'},'homeTeamOdds':{'team':{'id':'1'},'close':{'moneyLine':-120}},'awayTeamOdds':{'team':{'id':'2'},'close':{'moneyLine':100}}}]}
    def attach(self):return attachment(self.j,[self.r],self.s,self.o,'2026-12-23T00:00:00Z','a','b')
    def test_valid_close(self):
        a,status=self.attach();self.assertEqual(status,'matched');self.assertFalse(a['prediction_time_eligible']);self.assertFalse(a['clv_eligible']);self.assertIsNone(a['provider_quote_timestamp_utc']);self.assertAlmostEqual(a['p_home_no_vig'],.5217391304347826);checked(a)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'r.json';self.assertEqual(append(p,a),'created'); data=p.read_bytes();self.assertEqual(append(p,a),'existing');self.assertEqual(data,p.read_bytes())
    def test_open_not_close(self):
        for side in ('home','away'):
            d=self.o['items'][0][side+'TeamOdds'];d['open']=d.pop('close')
        self.assertEqual(self.attach(),(None,'no_verified_explicit_close'))
    def test_one_sided(self):
        del self.o['items'][0]['awayTeamOdds']['close'];self.assertEqual(self.attach(),(None,'no_verified_explicit_close'))
    def test_swap(self):
        self.o['items'][0]['homeTeamOdds']['team']['id']='2';self.assertEqual(self.attach(),(None,'no_verified_explicit_close'))
    def test_unfinished(self):
        self.s['header']['competitions'][0]['status']['type']['completed']=False;self.assertEqual(self.attach(),(None,'not_final'))
    def test_tip_changed(self):
        self.s['header']['competitions'][0]['date']='2026-12-22T21:01:00Z'
        with self.assertRaises(ValueError):self.attach()
    def test_parent_tampered(self):
        self.r['forecast']['model_version']='bad'
        with self.assertRaises(ValueError):self.attach()
    def test_conflicting_quotes(self):
        o=copy.deepcopy(self.o['items'][0]);o['homeTeamOdds']['close']['moneyLine']=-130;self.o['items'].append(o);self.assertEqual(self.attach(),(None,'no_verified_explicit_close'))
    def test_report_legacy_scope(self):
        a,status=self.attach()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'closing';root.mkdir()
            append(root/(event_key(self.j)+'.json'),a)
            r=report({event_key(self.j):[self.r]},root,Path(tmp)/'shadow')
            self.assertEqual(r['unique_final_game_closing_coverage']['legacy_no_membership_metadata_finals'],1)
            self.assertEqual(r['unique_final_game_closing_coverage']['legacy_no_membership_metadata_with_close'],1)
if __name__=='__main__':unittest.main()
