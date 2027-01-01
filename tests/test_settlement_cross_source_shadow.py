import unittest
from settlement_cross_source_shadow import ncaa_compare
class Tests(unittest.TestCase):
    def test_exact_final_only(self):
        candidate={'event':{'away':'Team A','home':'Team B','away_score':10,'home_score':20}}
        game={'game':{'away':{'names':{'full':'Team A'},'score':'10'},'home':{'names':{'full':'Team B'},'score':'20'},'gameState':'final','gameID':'123'}}
        self.assertEqual(ncaa_compare(candidate,{'games':[game]})['status'],'DISTINCT_PUBLISHER_SCORE_AGREEMENT')
        self.assertEqual(ncaa_compare(candidate,{'games':[game,game]})['status'],'NO_UNIQUE_EXACT_NCAA_TEAM_MATCH')
        game['game']['home']['score']='21'
        self.assertEqual(ncaa_compare(candidate,{'games':[game]})['status'],'SOURCE_DISAGREEMENT')
        game['game']['gameState']='live'
        self.assertEqual(ncaa_compare(candidate,{'games':[game]})['status'],'AWAITING_NCAA_FINAL')
if __name__=='__main__':unittest.main()
