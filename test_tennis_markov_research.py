import unittest
from tennis_serve_return_markov_research import game_win,tiebreak,match_distribution
class Markov(unittest.TestCase):
    def test_symmetric(self):
        for best in (3,5):
            r=match_distribution(.65,.65,best)
            self.assertAlmostEqual(sum(p for (a,b,g),p in r.items() if a>b),.5)
            self.assertAlmostEqual(sum(r.values()),1)
    def test_strength(self):
        r=match_distribution(.72,.56,3)
        self.assertGreater(sum(p for (a,b,g),p in r.items() if a>b),.65)
    def test_game(self):
        self.assertAlmostEqual(game_win(.5),.5)
        self.assertAlmostEqual(tiebreak(.5,.5,0,10),.5)
