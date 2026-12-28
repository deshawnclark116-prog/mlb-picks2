import unittest
from settlement_watchdog_git_shadow import append,replay
class GitState(unittest.TestCase):
    def test_two_separate_replays_and_dedupe(self):
        a={"provider":"SYNTHETIC_TEST","observation_id":"one","observed_at":"2026-12-28T14:00:00Z","status":"CONTRACT_ERROR"}
        b=dict(a,observation_id="two",observed_at="2026-12-28T14:01:00Z")
        first=append("",a);self.assertEqual(len(replay(first)["pending"]),0)
        second=append(first,b);self.assertEqual(len(replay(second)["pending"]),1)
        self.assertEqual(append(second,b),second)
        with self.assertRaises(ValueError):append(second,dict(b,status="SUCCESS"))
        with self.assertRaises(ValueError):replay(second.replace("CONTRACT_ERROR","SUCCESS",1))
    def test_non_shadow_blocked(self):
        with self.assertRaises(ValueError):append("",{"provider":"REAL","observation_id":"a","observed_at":"2026-12-28T14:00:00Z","status":"SUCCESS"})
