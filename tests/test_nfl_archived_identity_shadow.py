import unittest
from nfl_archived_identity_shadow import identity
class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.o={"team":"GB","opp":"CHI","player":"A. Smith"}
        self.p=[{"gsis_id":"1","pfr_id":"S1","display_name":"A Smith"}]
        self.r=[{"season":"2026","week":"16","team":"GB","gsis_id":"1","status":"ACT"}]
        self.s=[{"season":"2026","week":"16","team":"GB","opponent":"CHI","pfr_player_id":"S1","offense_snaps":"1","defense_snaps":"0","st_snaps":"0"}]
    def runcheck(self):return identity(self.o,self.p,self.r,self.s)["diagnostic"]
    def test_positive(self):self.assertEqual(self.runcheck(),"ARCHIVED_UNIQUE_ROSTER_ID_POSITIVE_SNAPS_CANDIDATE")
    def test_wrong_opponent(self):
        self.s[0]["opponent"]="DET";self.assertEqual(self.runcheck(),"ARCHIVED_ID_NO_UNIQUE_SNAP_ROW")
    def test_collision(self):
        self.p.append({"gsis_id":"2","pfr_id":"S1"});self.assertEqual(self.runcheck(),"ARCHIVED_PFR_ID_COLLISION")
    def test_no_zero(self):
        self.s[0]["offense_snaps"]="0";self.assertEqual(self.runcheck(),"ARCHIVED_ID_ZERO_SNAPS_REVIEW_NOT_DNP")
    def test_ambiguous(self):
        self.r.append(dict(self.r[0],gsis_id="2"));self.p.append(dict(self.p[0],gsis_id="2",pfr_id="S2"));self.assertEqual(self.runcheck(),"ARCHIVED_ROSTER_NAME_AMBIGUOUS")
