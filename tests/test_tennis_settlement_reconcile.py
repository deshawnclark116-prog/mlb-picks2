import unittest
from tennis_settlement_reconcile import join
def fixture():
 p={"tour":"atp","competition_id":"42","market":"moneyline","player1":"A B","player2":"C D","pick":"A B ML","model_prob":.6,"logged_at":"2026-09-01T10:00:00Z","start_time_utc":"2026-09-01T12:00:00Z"}
 r={**p,"scheduled_start_original":p["start_time_utc"],"result":"WIN"}
 return p,r,{"ledger_firstseen_entries":1,"scored":1,"excluded_by_reason":{},"results":[r]}
class T(unittest.TestCase):
 def test_missing_moneyline_is_audit_only(self):
  p,r,a=fixture();rows,orphans,c=join([p],a,{"results":[]})
  self.assertEqual(c["AUDIT_ONLY_NOT_IN_REGULAR_RECORD"],1);self.assertEqual(rows[0]["status"],"EXISTING_SINGLE_SOURCE_AUDIT")
 def test_legacy_conflict_not_overwritten(self):
  p,r,a=fixture();old=dict(p,result="miss");rows,orphans,c=join([p],a,{"results":[old]})
  self.assertEqual(c["HISTORICAL_RESULT_DISAGREEMENT"],1)
  self.assertEqual(rows[0]["historical_legacy_records"],[old])
 def test_edited_audit_projection_rejected(self):
  p,r,a=fixture();r["model_prob"]=.9
  with self.assertRaisesRegex(ValueError,"ORIGINAL_VALUE_MISMATCH"):join([p],a,{"results":[]})
if __name__=="__main__":unittest.main(verbosity=2)
