import copy,json,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from cbb_human_intelligence import validate,evidence_vector,report,walk_forward,FIELDS

GAMES=json.loads(Path("CBB_HUMAN_SOURCE_SEED_20261218.json").read_text())["games"]
class TestEvidence(unittest.TestCase):
    def setUp(self): self.g=copy.deepcopy(next(g for g in GAMES if g["game_id"]=="401922514"))
    def test_seed(self):
        r=report(GAMES); self.assertEqual(r["games"],19); self.assertEqual(r["with_reviewed_social"],0)
    def test_late(self):
        self.g["sources"][0]["observed_at"]=self.g["tip"]
        with self.assertRaises(ValueError): validate(self.g)
    def test_wrong_team(self):
        self.g["sources"][0]["team_id"]="wrong"
        with self.assertRaises(ValueError): validate(self.g)
    def test_reviewed_duplicate(self):
        x,_=evidence_vector(self.g); self.g["sources"].append(copy.deepcopy(self.g["sources"][0]))
        self.assertEqual(x,evidence_vector(self.g)[0])
    def test_unknown_distinguishable_from_known_absent(self):
        k=FIELDS.index("documented_practice_change")*6
        x,_=evidence_vector(self.g); self.assertEqual(x[k+5],0)
        self.g["sources"][-1]["facts"]["documented_practice_change"]=0
        self.assertEqual(evidence_vector(self.g)[0][k+5],1)
    def test_conflict_unknown(self):
        k=FIELDS.index("rest_days")*6
        self.g["sources"][1]["facts"]["rest_days"]=9
        self.assertEqual(evidence_vector(self.g)[0][k+4],0)
    def test_unread_social(self):
        self.g["social_attempts"][0]["facts"]={"confirmed_rotation_change":1}
        with self.assertRaises(ValueError): validate(self.g)
    def test_reviewed_profile_rejected(self):
        item=self.g["social_attempts"][0]
        item.update(status="reviewed",kind="official_team_social",published_date="2026-12-18",published_at=self.g["snapshot_observed"],account_verification_url=self.g["sources"][-1]["url"],note="test")
        with self.assertRaises(ValueError): validate(self.g)
    def test_exact_social_post(self):
        item=self.g["social_attempts"][0]
        item.update(url="https://x.com/BelmontMBB/status/123",status="reviewed",kind="official_team_social",published_date="2026-12-18",published_at=self.g["snapshot_observed"],account_verification_url=self.g["sources"][-1]["url"],note="synthetic test")
        self.assertIn(("a","social"),evidence_vector(self.g)[1])
    def test_not_enough_grades(self):
        self.assertEqual(walk_forward([])["evaluated"],0)
    def test_training_grade_cutoff(self):
        rows=[]; base=datetime(2026,9,1,tzinfo=timezone.utc)
        for i in range(14):
            g=copy.deepcopy(self.g); t=base+timedelta(days=i)
            g.update(game_id=str(i),snapshot_observed=t.isoformat(),baseline_observed=(t-timedelta(hours=1)).isoformat(),tip=(t+timedelta(hours=1)).isoformat())
            g["sources"]=[]; g["social_attempts"]=[]
            rows.append(dict(snapshot=g,home_win=i%2,grade_observed=(t+timedelta(hours=2)).isoformat()))
        self.assertEqual(walk_forward(rows,min_train=10)["evaluated"],4)
        # A late grade cannot become available retroactively.
        rows[0]["grade_observed"]=(base+timedelta(days=30)).isoformat()
        self.assertEqual(walk_forward(rows,min_train=10)["evaluated"],3)
if __name__=="__main__": unittest.main()
