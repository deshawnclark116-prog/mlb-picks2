import unittest
from datetime import date
from cbb_human_novelty_audit import classify,audit
class Tests(unittest.TestCase):
 def test_distinguishes_absence(self):
    self.assertEqual(classify("confirmed_out",[0,0,0],[],None),"absence_already_visible_in_recent_boxes")
    self.assertEqual(classify("confirmed_out",[20,20,20],[],["1",60]),"active_receipt_exposure_now_out")
    self.assertEqual(classify("confirmed_out",None,[],None),"insufficient_rotation_history")
 def test_uncertain_and_future(self):
    self.assertEqual(classify("uncertain",[30]*3,[],["1",90]),"unresolved_no_adjustment")
    self.assertEqual(classify("not_yet_eligible",None,[],None),"future_addition_not_todays_rotation")
 def test_already_visible(self):
    self.assertEqual(classify("established_return",[20]*3,[],None),"return_already_visible_in_recent_boxes")
    self.assertEqual(classify("observed_role_change",[23]*3,[10]*3,None),"observed_minutes_increase_already_in_boxes")
 def test_cutoff_and_missing_box(self):
    r={"id":"g","sha":"a"*64,"h":"1","a":"2","seen":"2026-12-18T02:00:00Z","tip":"2026-12-19T00:00:00Z","hs":[0,[["3.0",30]]]}
    e={"game_id":"g","receipt_sha":"a"*64,"side":"h","team_id":"1","reviewed_at":"2026-12-18T18:00:00Z","source_url":"https://school.test/article","status":"confirmed_out","player":"Test Player"}
    games=[{"id":str(d),"day":date(2026,12,d),"teams":["1","2"],"completed":True} for d in range(10,19)]
    b={(str(d),"1"):{str(i):(40,"Other "+str(i)) for i in range(4,9)} for d in range(10,19)}
    b[("12","1")]["3"]=(10,"Test Player")
    o=audit([e],{"g":r},games,b)["events"][0]
    self.assertEqual(o["prior_game_ids"][:3],["16","15","14"])
    self.assertEqual(o["classification"],"active_receipt_exposure_now_out")
    del b[("15","1")]
    self.assertEqual(audit([e],{"g":r},games,b)["events"][0]["classification"],"insufficient_rotation_history")
    with self.assertRaises(ValueError):audit([dict(e,team_id="2")],{"g":r},games,b)
if __name__=="__main__":unittest.main()
