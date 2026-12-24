import unittest
from replacement import allocate
R=["creator","interior"]
def player(id,b,cap,weights,fit,status="available"):
    return dict(id=id,baseline=b,cap=cap,weights=dict(zip(R,weights)),fit=dict(zip(R,fit)),status=status)
class ReplacementTests(unittest.TestCase):
    def fixture(self):
        return [player("creator",30,40,[1,0],[1,0],"out"),player("center",30,40,[0,1],[0,1],"out"),
            player("backup",20,40,[.5,.5],[1,1]),player("g",25,40,[1,0],[1,0]),
            player("c",25,40,[0,1],[0,1]),player("w1",25,40,[.5,.5],[.5,.5]),
            player("w2",25,35,[.5,.5],[.5,.5]),player("w3",20,35,[.5,.5],[.5,.5])]
    def test_joint_cap(self):
        r=allocate(self.fixture(),R)
        self.assertEqual(r["status"],"SCENARIO_ALLOCATION")
        self.assertAlmostEqual(r["total_minutes"],200)
        self.assertLessEqual(r["players"]["backup"]["added_minutes"],20+1e-6)
        self.assertAlmostEqual(sum(v["added_minutes"] for v in r["players"].values()),60)
    def test_infeasible(self):
        p=self.fixture()
        for a in p:
            if a["status"]=="available":a["cap"]=a["baseline"]
        self.assertEqual(allocate(p,R)["status"],"INFEASIBLE_MINUTES_CAP")
    def test_unknown_status(self):
        p=self.fixture();p[0]["status"]="game_time_decision"
        with self.assertRaises(ValueError):allocate(p,R)
    def test_no_vacancy(self):
        p=self.fixture()
        for a in p:a["status"]="available"
        self.assertEqual(allocate(p,R)["status"],"NO_VACATED_MINUTES")
    def test_role_deficit(self):
        p=self.fixture()
        for a in p:
            if a["status"]=="available":a["fit"]["creator"]=0
        r=allocate(p,R)
        self.assertAlmostEqual(r["compatibility_weighted_deficit_minutes"]["creator"],30)
if __name__=="__main__":unittest.main()
