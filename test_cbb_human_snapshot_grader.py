import unittest,copy,json
from pathlib import Path
from cbb_human_snapshot_grader import join
class TestGrade(unittest.TestCase):
    def setUp(self):
        self.g=json.loads(Path("CBB_HUMAN_SOURCE_SEED_20261218.json").read_text())["games"][0]
        g=self.g;self.r=dict(id=g["game_id"],sha=g["receipt_sha"],h=g["home_id"],a=g["away_id"],tip=g["tip"],seen=g["baseline_observed"],p=g["prob_home"],g=None)
    def test_pending_and_dedup(self):
        graded,pending=join([self.g,self.g],[self.r]);self.assertEqual(len(pending),1);self.assertEqual(graded,[])
    def test_grade_match(self):
        self.r["g"]=["2026-12-19T23:00:00Z",70,65,"GRADED"]
        a,b=join([self.g],[self.r]);self.assertEqual(a[0]["home_win"],1);self.assertFalse(b)
    def test_grade_leakage(self):
        self.r["g"]=[self.g["tip"],70,65,"GRADED"]
        with self.assertRaises(ValueError):join([self.g],[self.r])
    def test_sha_mismatch(self):
        self.r["sha"]="0"*64
        with self.assertRaises(ValueError):join([self.g],[self.r])
if __name__=="__main__":unittest.main()
