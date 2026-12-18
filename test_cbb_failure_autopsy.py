import unittest
from cbb_failure_autopsy import decompose
class Tests(unittest.TestCase):
 def test_exact_split(self):
    a=dict(score=85,fga=60,fgm=30,tpm=10,ftm=15,fta=20,to=12,**{"or":8})
    b=dict(score=70,fga=55,fgm=25,tpm=8,ftm=12,fta=16,to=15,**{"or":7})
    d=decompose(a,b);self.assertAlmostEqual(sum(d.values()),15);self.assertGreater(d["shot_accuracy"],0);self.assertGreater(d["turnovers"],0)
    for k,v in decompose(b,a).items():self.assertAlmostEqual(v,-d[k])
 def test_invalid_score(self):
    a=dict(score=100,fga=60,fgm=30,tpm=10,ftm=15,fta=20,to=12,**{"or":8})
    b=dict(a,score=85)
    with self.assertRaises(ValueError):decompose(a,b)
