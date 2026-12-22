import unittest
from cbb_checkpoint_scope import metadata,count_di_games
from collections import Counter
class TestScope(unittest.TestCase):
    def setUp(self):self.job=dict(home_team_id='a',away_team_id='b')
    def test_missing_is_unknown_not_non_di(self):
        m=metadata(self.job,None,dict(status='unavailable'),None,None)
        self.assertIsNone(m['di_graph_training_edge_eligible'])
        self.assertIsNone(m['sparse_team_under_four_di_games'])
        self.assertEqual(m['exhibition_status'],'unverified')
    def test_unlisted_and_sparse_independent(self):
        m=metadata(self.job,{'a'},dict(status='available'),Counter(a=8),'2026-12-21')
        self.assertTrue(m['home_di_provider_listed'])
        self.assertFalse(m['away_di_provider_listed'])
        self.assertFalse(m['di_graph_training_edge_eligible'])
        self.assertTrue(m['sparse_team_under_four_di_games'])
        self.assertEqual(m['exhibition_status'],'unverified')
        self.assertTrue(m['metadata_only_no_serving_exclusion_applied'])
    def test_listed_but_sparse(self):
        m=metadata(self.job,{'a','b'},dict(status='available'),Counter(a=8,b=2),'2026-12-21')
        self.assertTrue(m['di_graph_training_edge_eligible'])
        self.assertTrue(m['sparse_team_under_four_di_games'])
if __name__=='__main__':unittest.main()
