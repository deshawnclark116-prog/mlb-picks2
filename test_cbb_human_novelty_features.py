import unittest
from cbb_human_novelty_features import features
def event(id,c,share=None):
    return dict(game_id="g",team_id="1",side="h",athlete_id=id,player=id,classification=c,receipt_sha="a"*64,reviewed_at="2026-12-18T18:00:00Z",receipt_top_six_entry=None if share is None else [id,30,share])
class TestFeatures(unittest.TestCase):
    def test_visible_not_counted_again(self):
        o=features({"events":[event("a","absence_already_visible_in_recent_boxes"),event("b","observed_minutes_increase_already_in_boxes",.2)]})[0]
        self.assertEqual(o["previously_visible_events"],2);self.assertEqual(o["known_receipt_rotation_share_confirmed_out"],0)
    def test_unknown_is_not_out(self):
        o=features({"events":[event("a","unresolved_no_adjustment",.11),event("b","unresolved_no_adjustment"),event("c","active_receipt_exposure_now_out",.13)]})[0]
        self.assertEqual(o["known_receipt_rotation_share_confirmed_out"],.13);self.assertEqual(o["known_receipt_rotation_share_uncertain"],.11);self.assertEqual(o["uncertain_events_without_top_six_share"],1);self.assertIsNone(o["probability_adjustment"])
    def test_no_double_count(self):
        e=event("a","unresolved_no_adjustment",.1)
        with self.assertRaises(ValueError):features({"events":[e,e]})
    def test_no_unreviewed_team(self):self.assertEqual(features({"events":[]}),[])
if __name__=="__main__":unittest.main()
