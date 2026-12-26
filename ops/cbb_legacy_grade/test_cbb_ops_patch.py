import importlib, json, tempfile, unittest
from pathlib import Path
from datetime import datetime, timezone, timedelta
import pandas as pd
from cbb_legacy_final_identity import align_final, FinalIdentityError
from cbb_empty_slate_guard import verify

class OpsTests(unittest.TestCase):
    def setUp(self):
        self.tip="2026-11-29T03:30:00+00:00"
        self.g={"game_id":"401920536","home_team_id":"97","away_team_id":"156","neutral_site":True,"tip_utc":self.tip}
        self.f={"game_id":"401920536","completed":True,"home_team_id":"156","away_team_id":"97","home_score":69,"away_score":96}
        self.meta={"401920536":[dict(self.f,tip_utc=self.tip,neutral_site=True)]}
        self.official={"game_id":"401920536","competition_id":"401920536","completed":True,"neutral_site":True,"tip_utc":self.tip,"scores":{"156":69.0,"97":96.0},"source_url":"fixture","source_sha256":"fixture"}
    def test_alignment(self):
        x,e=align_final(self.g,self.f,self.meta,lambda _:self.official)
        self.assertEqual((x["home_score"],x["away_score"]),(96,69))
        self.assertEqual((self.f["home_score"],self.f["away_score"]),(69,96))
        self.assertEqual(e["type"],"verified_neutral_orientation_reversal")
    def test_non_neutral(self):
        with self.assertRaises(FinalIdentityError):align_final(dict(self.g,neutral_site=False),self.f,self.meta,lambda _:self.official)
    def test_missing_metadata(self):
        with self.assertRaises(FinalIdentityError):align_final(self.g,self.f,{},lambda _:self.official)
    def test_tip_mismatch(self):
        with self.assertRaises(FinalIdentityError):align_final(self.g,self.f,self.meta,lambda _:dict(self.official,tip_utc="2026-11-29T03:31:00Z"))
    def test_score_mismatch(self):
        with self.assertRaises(FinalIdentityError):align_final(self.g,self.f,self.meta,lambda _:dict(self.official,scores={"97":95,"156":69}))
    def test_different_pair(self):
        with self.assertRaises(FinalIdentityError):align_final(self.g,dict(self.f,home_team_id="1"),self.meta,lambda _:self.official)
    def test_grade_all_families(self):
        for module,model in (("cbb_challenger_forward_grade","incumbent_reconstruction"),("cbb_distinct_forward_grade","graph_blend"),("cbb_independent_forward_grade","independent_v3")):
            m=importlib.import_module(module)
            with tempfile.TemporaryDirectory() as t:
                root=Path(t);(root/"receipts").mkdir()
                g=dict(self.g,models={model:{"p_home_win":.7,"p_away_win":.3}},score_models={model:{"home_margin":20,"total":165}})
                row={"family":m.FAMILY,"captured_utc":"2026-11-29T01:30:00Z","data_asof_utc":"2026-11-29T01:00:00Z","game":g}
                row["sha256"]=m.digest(row)
                p=root/"receipts"/"401920536.json";p.write_text(json.dumps(row));before=p.read_bytes()
                # An independent conflicting receipt must be quarantined without blocking the good one.
                bad=dict(row,game=dict(g,game_id="3",home_team_id="4"))
                bad.pop("sha256");bad["sha256"]=m.digest(bad)
                (root/"receipts"/"3.json").write_text(json.dumps(bad))
                finals={self.g["game_id"]:self.f,"3":dict(self.f,game_id="3")}
                report=m.run_grade(root,finals,self.meta,lambda _:self.official)
                self.assertEqual(report["new_grades"],1)
                self.assertEqual(len(report["quarantined_identity"]),1)
                graded=json.loads((root/"grades"/p.name).read_text())
                self.assertEqual(graded["home_score"],96)
                self.assertTrue(graded["models"][model]["correct"])
                self.assertEqual(p.read_bytes(),before)
                self.assertEqual(m.run_grade(root,finals,self.meta,lambda _:self.official)["new_grades"],0)
    def test_empty_guard(self):
        f={"primary_model":"CBB_HYBRID_V1","game_predictions":[],"generated_utc":"2026-12-24T19:33:39Z"}
        s=pd.DataFrame([{"game_id":"1","season":2027,"game_date_time":"2026-12-23T19:00:00Z","status_type_completed":True},
                        {"game_id":"2","season":2027,"game_date_time":"2026-12-27T19:00:00Z","status_type_completed":False}])
        self.assertEqual(verify(f,s)["status"],"EMPTY_SLATE_OK")
        with self.assertRaises(ValueError):verify(f,s.iloc[:1])
        s.loc[1,"game_date_time"]="2026-12-25T19:00:00Z"
        with self.assertRaises(ValueError):verify(f,s)
        with self.assertRaises(ValueError):verify(f,pd.DataFrame())

if __name__=="__main__":unittest.main()
