import unittest
from cbb_tactical_shadow_grader import grade
class TestShadow(unittest.TestCase):
 def test_exact_receipt_and_gate(self):
    r=dict(id="1",sha="a"*64,tip="2026-12-19T00:00:00Z",seen="2026-12-18T02:00:00Z",p=.49,g=["2026-12-19T03:00:00Z",80,70,"GRADED"])
    x=dict(game_id="1",receipt_sha=r["sha"],tip=r["tip"],baseline_observed=r["seen"],observed_at="2026-12-18T18:00:00Z",champion=.49,challenger=.51,is_competitive=True)
    self.assertEqual(grade({"games":[x]},[r])["competitive"]["rescued"],1)
    with self.assertRaises(ValueError):grade({"games":[dict(x,receipt_sha="bad")]},[r])
    with self.assertRaises(ValueError):grade({"games":[dict(x,observed_at=r["tip"])]},[r])
    r["p"]=.9
    with self.assertRaises(ValueError):grade({"games":[dict(x,champion=.9,is_competitive=False)]},[r])
    r["p"]=1.;self.assertEqual(grade({"games":[dict(x,champion=1.,challenger=1.,is_competitive=False)]},[r])["all"]["champion"]["wins"],1)
if __name__=="__main__":unittest.main()
