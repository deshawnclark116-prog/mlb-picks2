import unittest
from settlement_quality_gate import accuracy_bounds, probability_metrics, paired_event_metrics, watchdog_alerts, coverage_alerts, archived_quote_metrics, reliability_bins

class QualityGateTests(unittest.TestCase):
    def test_cfb_bounds(self):
        r=accuracy_bounds(1677,977,659)
        self.assertAlmostEqual(r['worst_case'],1677/3313)
        self.assertAlmostEqual(r['best_case'],2336/3313)
        self.assertTrue(r['bounds_required'])
    def test_exact_nhl_directional_bounds(self):
        r=accuracy_bounds(43,43,13)
        self.assertAlmostEqual(r['worst_case'],43/99)
        self.assertAlmostEqual(r['best_case'],56/99)
    def test_no_decisions_and_exclusions(self):
        self.assertIsNone(accuracy_bounds(0,0,0,pushes=3,voids=4)['verified_hit_rate'])
        self.assertEqual(accuracy_bounds(4,2,3,pushes=5,voids=7)['eligible_possible_decisions'],9)
        self.assertFalse(accuracy_bounds(99,0,1)['bounds_required'])
    def test_invalid_counts(self):
        with self.assertRaises(ValueError): accuracy_bounds(0,0,-1)
    def test_paired_same_event(self):
        r=paired_event_metrics({'v4':[('A',.8,1),('B',.8,0)],'v6':[('A',.6,1),('C',.9,1)]})
        self.assertEqual(r['common_events'],['A'])
        self.assertEqual(r['metrics']['v4']['wins'],1)
    def test_repeated_event_rejected(self):
        with self.assertRaises(ValueError):paired_event_metrics({'v4':[('A',.8,1),('A',.7,1)]})
    def test_inconsistent_event_rejected(self):
        with self.assertRaises(ValueError):paired_event_metrics({'v4':[('A',.8,1)],'v6':[('A',.7,0)]})
    def test_numeric_probability_contract(self):
        r=probability_metrics([(.7,1),(.3,0)])
        self.assertAlmostEqual(r['brier'],.09)
        with self.assertRaises(ValueError):probability_metrics([(1.1,1)])
    def test_injected_contract_failure_mismatch_and_stale(self):
        alerts=watchdog_alerts([
            {'prediction_id':'mismatch','status':'IDENTITY_UNRESOLVED'},
            {'prediction_id':'stale','status':'AWAITING_OFFICIAL','event_final_utc':'2026-12-26T11:00:00Z'},
            {'prediction_id':'provisional','status':'SINGLE_SOURCE_PROVISIONAL','event_final_utc':'2026-12-26T11:00:00Z'},
        ],[
            {'provider':'NHL','http_status':400,'consecutive_contract_failures':2},
            {'provider':'soccer','training_integrity_failed':True},
            {'provider':'retry-once','http_status':400,'consecutive_contract_failures':1},
        ],'2026-12-26T18:00:00Z')
        self.assertEqual({a['code'] for a in alerts},{'PROVIDER_CONTRACT_FAILURE','TRAINING_INTEGRITY_FAILED','IDENTITY_MISMATCH','UNGRADED_PAST_GRACE'})
        self.assertTrue(next(a for a in alerts if a['code']=='PROVIDER_CONTRACT_FAILURE')['circuit_open'])
        self.assertNotIn('provisional',{a['scope'] for a in alerts})
        self.assertNotIn('retry-once',{a['scope'] for a in alerts})
    def test_model_coverage_not_sport_aggregate(self):
        rows=[{'sport':'NBA','model_version':'V5','status':'VERIFIED_FINAL'}]*100
        rows += [{'sport':'NBA','model_version':'V2','status':'AWAITING_OFFICIAL'}]
        self.assertEqual(coverage_alerts(rows)[0]['scope'],'NBA:V2')
    def test_stale_and_disagreement(self):
        alerts=watchdog_alerts([{'prediction_id':'x','status':'SOURCE_DISAGREEMENT'}],
          [{'provider':'ESPN','last_successful_fetch_utc':'2026-12-25T00:00:00Z'}],
          '2026-12-26T12:00:00Z')
        self.assertEqual({r['code'] for r in alerts},{'GRADING_FETCH_STALE','SOURCE_DISAGREEMENT'})

    def test_reliability_bins_include_one_and_boundaries_once(self):
        r=reliability_bins([(.5,0),(.65,1),(1,1)])
        self.assertEqual(sum(x['n'] for x in r),3)
        self.assertEqual(r[-1]['n'],1)
    def test_quote_diagnostic_does_not_claim_clv(self):
        r=archived_quote_metrics([(200,.4,1),(-200,.4,0)])
        self.assertAlmostEqual(r['equal_unit_counterfactual_net'],1.)
        self.assertIsNone(r['clv'])
        self.assertIsNone(r['no_vig_implied'])

if __name__=='__main__':unittest.main()
